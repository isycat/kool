package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.FrameData
import de.fabmax.kool.KoolContext
import de.fabmax.kool.PassData
import de.fabmax.kool.math.Vec2i
import de.fabmax.kool.math.Vec3i
import de.fabmax.kool.modules.ksl.KslComputeShader
import de.fabmax.kool.modules.ksl.KslShader
import de.fabmax.kool.pipeline.*
import de.fabmax.kool.pipeline.ComputePipeline
import de.fabmax.kool.pipeline.Texture
import de.fabmax.kool.pipeline.backend.BackendFeatures
import de.fabmax.kool.pipeline.backend.BackendProvider
import de.fabmax.kool.pipeline.backend.DeviceCoordinates
import de.fabmax.kool.pipeline.backend.RenderBackend
import de.fabmax.kool.pipeline.backend.gl.pxSize
import de.fabmax.kool.pipeline.backend.stats.BackendStats
import de.fabmax.kool.pipeline.backend.wgsl.WgslGenerator
import de.fabmax.kool.scene.Scene
import de.fabmax.kool.util.*
import de.fabmax.kool.util.Buffer
import de.fabmax.kool.util.Color
import io.ygdrasil.webgpu.*
import kotlinx.coroutines.CompletableDeferred
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.measureTimedValue

internal expect fun isRenderBackendWgpu4kSupported(): Boolean

internal expect suspend fun createRenderBackendWgpu4k(ctx: KoolContext): RenderBackendWgpu4k

abstract class RenderBackendWgpu4k(
    val ctx: KoolContext,
    val surface: WgpuSurface,
    numSamples: Int,
    val adapterProvider: suspend () -> GPUAdapter
) : RenderBackend, GPUBackend {
    override val name: String = "wgpu4k"

    /** Whether GPU timestamps may be asked for: where a frame that writes them is never finished, they are not. */
    protected open val isTimestampQueryUsable: Boolean = true
    override val apiName: String = "WebGPU"
    override val deviceName: String = "wgpu4k"
    override val deviceCoordinates: DeviceCoordinates = DeviceCoordinates.WEB_GPU
    override lateinit var features: BackendFeatures; protected set

    /** The size the surface was last configured for; no size before it has been. */
    var renderSize = Vec2i.ZERO
        private set

    /**
     * Whether the frame rendered last was drawn and presented: not where the surface had no area, or no texture to give
     * (a window's surface out of date or lost, as while its window changes size), or the frame failed as it was drawn.
     */
    var isLastFramePresented = false
        private set

    /** How many frames were not drawn, the surface having no area or no texture to draw them into. */
    var framesSkipped = 0
        private set

    /** What asking the surface for each frame's texture has come to since this backend was made. */
    var surfaceAsks = SurfaceAsks()
        private set

    /** How many times the GPU has refused something asked of it (a validation, memory or internal error), and the last. */
    var uncapturedErrors = 0
        private set
    var lastUncapturedError: String? = null
        private set

    /**
     * Told of whatever the GPU refuses. Such an error is written to the log and counted, and the frame goes on: left to
     * the native library, it ends the process.
     */
    private fun refused(error: GPUError) {
        try {
            uncapturedErrors++
            lastUncapturedError = error.message
            logE { "The GPU refused: ${error.message}" }
        } catch (_: Throwable) {
            // Called from native code: nothing thrown may go back into it.
        }
    }

    override lateinit var device: GPUDevice
        protected set

    /** Whether the device is lost: nothing is drawn from then on. False where the platform can't say. */
    open val isLost: Boolean get() = false

    val canvasFormat: GPUTextureFormat
        get() = surface.format

    internal lateinit var textureLoader: WgpuTextureLoader
        private set

    var isTimestampQuerySupported = false
        private set
    internal val timestampQuery: WgpuTimestamps by lazy { WgpuTimestamps(128, this) }

    /**
     * How many times the render thread has waited for the GPU to map a buffer: wgpu4k's mapAsync polls the device until
     * it is idle. Only what is read back for a caller who waits for it does: a frame copied to the host, a readback.
     */
    var waitingMaps = 0
        internal set

    val pipelineManager = WgpuPipelineManager(this)
    internal val screenPass = WgpuScreenPass(this, numSamples)

    private val gpuReadbacks = mutableListOf<GpuReadback>()

    override val frameGpuTime: Duration = 0.0.seconds

    val clearHelper: ClearHelper by lazy { ClearHelper(this) }
    private val passEncoderState = RenderPassEncoderState(this)

    internal suspend fun initContext() {
        val adapter = adapterProvider()
        adapter.info.let { logI { "wgpu adapter: ${it.description}, vendor ${it.vendor}, device ${it.device}, ${it.architecture}" } }
        val availableFeatures = mutableSetOf<GPUFeatureName>()
        adapter.features
            .forEach { feature -> availableFeatures.add(feature) }
        logD { "Available GPUAdapter features:" }
        availableFeatures.forEach { logD { it.name } }

        val requiredFeatures = mutableListOf<GPUFeatureName>()
        if (isTimestampQueryUsable && GPUFeatureName.TimestampQuery in availableFeatures) {
            logI { "Enabling WebGPU timestamp-query feature" }
            requiredFeatures.add(GPUFeatureName.TimestampQuery)
            isTimestampQuerySupported = true
        }
        if (GPUFeatureName.RG11B10UfloatRenderable in availableFeatures) {
            logI { "Enabling rg11b10ufloat-renderable feature" }
            requiredFeatures.add(GPUFeatureName.RG11B10UfloatRenderable)
        }

        val deviceDesc = DeviceDescriptor(requiredFeatures, onUncapturedError = ::refused)
        device = adapter.requestDevice(deviceDesc)
            .getOrThrow()

        features = BackendFeatures(
            computeShaders = true,
            cubeMapArrays = true,
            reversedDepth = true,
            maxSamples = 4,
            readWriteStorageTextures = false,
            depthOnlyShaderColorOutput = Color.BLACK,
            maxComputeWorkGroupsPerDimension = Vec3i(
                device.limits.maxComputeWorkgroupsPerDimension.toInt(),
                device.limits.maxComputeWorkgroupsPerDimension.toInt(),
                device.limits.maxComputeWorkgroupsPerDimension.toInt(),
            ),
            maxComputeWorkGroupSize = Vec3i(
                device.limits.maxComputeWorkgroupSizeX.toInt(),
                device.limits.maxComputeWorkgroupSizeY.toInt(),
                device.limits.maxComputeWorkgroupSizeZ.toInt(),
            ),
            maxComputeInvocationsPerWorkgroup = device.limits.maxComputeInvocationsPerWorkgroup.toInt(),
        )

        textureLoader = WgpuTextureLoader(this)
        logI { "WebGPU context created" }
    }

    /**
     * The surface's size now, no more either way than the device can make a texture: nothing where it has no area, as a
     * minimized window's has none.
     */
    private fun surfaceSize(): Vec2i {
        val most = device.limits.maxTextureDimension2D.toInt()
        return surface.size.let { Vec2i(it.x.coerceIn(0, most), it.y.coerceIn(0, most)) }
    }

    /** Whether the surface was late with the texture it was last asked for. */
    private var isSurfaceLate = false

    /**
     * How frames are presented, the first of these the surface offers: Mailbox by default, which shows the newest
     * frame at each refresh and never waits for one, so a frame drawn in under a refresh is shown at the next; Fifo,
     * which every surface offers, queues frames and waits while its queue is full. Taken up when the surface is next
     * configured.
     */
    var presentModesWanted: List<PresentMode> = listOf(PresentMode.Mailbox, PresentMode.Fifo)

    /** How frames are presented now: the mode the surface was last configured with; Fifo where it offers no other. */
    var presentMode: PresentMode = PresentMode.Fifo
        private set

    /** Whether frames are presented as the newest at each refresh (Mailbox) where the surface offers it: false asks for Fifo. */
    var mailboxWanted: Boolean
        get() = PresentMode.Mailbox in presentModesWanted
        set(value) {
            presentModesWanted = if (value) listOf(PresentMode.Mailbox, PresentMode.Fifo) else listOf(PresentMode.Fifo)
        }

    /** The name of [presentMode], for those who do not see the WebGPU binding's types. */
    val presentModeName: String get() = presentMode.name

    /**
     * Configures the surface for [size], which has an area: before its first frame, whenever its size changes, and
     * [again] where it gave no texture as it was.
     */
    private fun configureSurface(size: Vec2i, again: Boolean = false) {
        renderSize = size
        if (again) surfaceAsks = surfaceAsks.copy(configuredAgain = surfaceAsks.configuredAgain + 1)
        val offered = surface.presentModes
        presentMode = presentModesWanted.firstOrNull { it in offered } ?: PresentMode.Fifo
        surface.configure(
            SurfaceConfiguration(
                device,
                surface.format,
                // Copied from where the screen pass renders it with one sample per pixel (frame copies).
                usage = setOf(GPUTextureUsage.RenderAttachment, GPUTextureUsage.CopySrc),
                viewFormats = setOf(surface.format),
                presentMode = presentMode,
            ),
            size
        )
    }

    /** Asks the surface for this frame's texture, counting the ask, its answer and how long it took. */
    private fun askSurface(): SurfaceAnswer {
        val (answer, took) = measureTimedValue { surface.acquire() }
        surfaceAsks = surfaceAsks.asked(answer, took)
        if (answer != SurfaceAnswer.GIVEN) logW { "The surface gave no texture: $answer after ${took.inWholeMilliseconds} ms" }
        return answer
    }

    /**
     * Takes the texture this frame is drawn into, the surface configured for its size now, and says whether there is one.
     * The surface's textures keep the size it was configured for, and a window changes size on another thread: a surface
     * that gives no texture because it is out of date or lost is configured once more, for the size it has by then, and
     * asked once more. One late with its texture has been waited on for as long as the library waits, and is not asked
     * again in this frame: it is configured again before the next, as one that only then turns out to be out of date
     * needs. Where it gives none, or has no area, the frame is not drawn.
     */
    private fun acquireSurfaceTexture(): Boolean {
        val size = surfaceSize()
        if (size.x == 0 || size.y == 0) return false
        if (size != renderSize || isSurfaceLate) configureSurface(size, again = isSurfaceLate)
        val first = askSurface()
        if (first != SurfaceAnswer.STALE) return taken(first)
        val now = surfaceSize()
        if (now.x == 0 || now.y == 0) return false
        configureSurface(now, again = true)
        return taken(askSurface())
    }

    /** Whether [answer], the surface's last in this frame, gave a texture; where it was late, the next frame knows. */
    private fun taken(answer: SurfaceAnswer): Boolean {
        isSurfaceLate = answer == SurfaceAnswer.LATE
        return answer == SurfaceAnswer.GIVEN
    }

    protected suspend fun renderFrameSuspending(frameData: FrameData, ctx: KoolContext) {
        BackendStats.resetPerFrameCounts()
        isLastFramePresented = false
        if (isLost) return failReadbacks(IllegalStateException("The GPU device is lost"))
        // Before anything is encoded: the screen pass sizes its own attachments from the texture it is given.
        if (!acquireSurfaceTexture()) {
            framesSkipped++
            // What was asked to be read back is read back all the same, as it stands: a surface giving no texture
            // frame after frame, as a hidden or minimised window's, never keeps a caller waiting on it.
            readBackAlone()
            return
        }
        try {
            passEncoderState.beginFrame()

            frameData.preparePipelines()
            frameData.executePasses()

            passEncoderState.ensureRenderPassInactive()
            if (gpuReadbacks.isNotEmpty()) {
                // copy all buffers requested for readback to temporary buffers using the current command encoder
                copyReadbacks(passEncoderState.encoder)
            }
            timestampQuery.resolve(passEncoderState.encoder)
            surface.encodeOutput(passEncoderState.encoder)
            passEncoderState.endFrame()

            timestampQuery.readTimestamps()
            if (gpuReadbacks.isNotEmpty()) {
                // after encoder is finished and submitted, temp buffers can be mapped for readback
                mapReadbacks()
            }

            surface.present()
            isLastFramePresented = !isLost
        } finally {
            // A frame that failed leaves nothing behind for the next: no pass open, no texture of the surface held.
            if (!isLastFramePresented) {
                passEncoderState.abandonFrame()
                surface.discard()
                // Readbacks copied in the frame that failed are told so, never copied again over the buffers they had.
                if (gpuReadbacks.any { it.mapBuffer != null }) failReadbacks(IllegalStateException("The frame reading it back failed"))
            }
        }
    }

    private suspend fun FrameData.preparePipelines() {
        forEachPass { passData ->
            val t = Time.precisionTime
            passData.forEachView { viewData ->
                viewData.drawQueue.forEach { cmd ->
                    // A pipeline made already is prepared without a suspending call, which makes an object of every call.
                    val made = cmd.pipeline.pipelineBackend as? WgpuDrawPipeline
                    if (made != null) made.updateGeometry(cmd) else pipelineManager.prepareDrawPipeline(cmd)
                }
            }
            passData.gpuPass.tRecord = (Time.precisionTime - t).seconds
        }
    }

    private suspend fun FrameData.executePasses() {
        forEachPass { passData -> passData.executePass(passEncoderState) }
    }

    private suspend fun PassData.executePass(passEncoderState: RenderPassEncoderState) {
        val pass = gpuPass
        val t = Time.precisionTime
        when (pass) {
            is Scene.ScreenPass -> screenPass.renderScene(this, passEncoderState)
            is OffscreenPass2d -> pass.draw(this, passEncoderState)
            is OffscreenPassCube -> pass.draw(this, passEncoderState)
            is ComputePass -> pass.dispatch(passEncoderState)
            else -> throw IllegalArgumentException("Offscreen pass type not implemented: $this")
        }
        pass.tRecord = (Time.precisionTime - t).seconds
    }

    private suspend fun OffscreenPass2d.draw(passData: PassData, passEncoderState: RenderPassEncoderState) {
        (impl as WgpuOffscreenPass2d).draw(passData, passEncoderState)
    }

    private suspend fun OffscreenPassCube.draw(passData: PassData, passEncoderState: RenderPassEncoderState) {
        (impl as WgpuOffscreenPassCube).draw(passData, passEncoderState)
    }

    private suspend fun ComputePass.dispatch(passEncoderState: RenderPassEncoderState) {
        passEncoderState.ensureRenderPassInactive()
        (impl as WgpuComputePass).dispatch(passEncoderState.encoder)
    }

    override fun cleanup(ctx: KoolContext) {
        // do nothing for now
    }

    override fun generateKslShader(shader: KslShader, pipeline: DrawPipeline): ShaderCode {
        val output = WgslGenerator.generateProgram(shader.program, pipeline)
        return WebGpuShaderCode(
            vertexSrc = output.vertexSrc,
            vertexEntryPoint = output.vertexEntryPoint,
            fragmentSrc = output.fragmentSrc,
            fragmentEntryPoint = output.fragmentEntryPoint
        )
    }

    override fun generateKslComputeShader(shader: KslComputeShader, pipeline: ComputePipeline): ComputeShaderCode {
        val output = WgslGenerator.generateComputeProgram(shader.program, pipeline)
        return WebGpuComputeShaderCode(
            computeSrc = output.computeSrc,
            computeEntryPoint = output.computeEntryPoint
        )
    }

    override fun createOffscreenPass2d(parentPass: OffscreenPass2d): OffscreenPass2dImpl {
        return WgpuOffscreenPass2d(parentPass, this)
    }

    override fun createOffscreenPassCube(parentPass: OffscreenPassCube): OffscreenPassCubeImpl {
        return WgpuOffscreenPassCube(parentPass, this)
    }

    override fun createComputePass(parentPass: ComputePass): ComputePassImpl {
        return WgpuComputePass(parentPass, this)
    }

    override fun <T: ImageData> uploadTextureData(tex: Texture<T>) = textureLoader.loadTexture(tex)

    override fun downloadBuffer(buffer: GpuBuffer, deferred: CompletableDeferred<Unit>, resultBuffer: Buffer) {
        gpuReadbacks += ReadbackStorageBuffer(buffer, deferred, resultBuffer)
    }

    override fun downloadTextureData(texture: Texture<*>, deferred: CompletableDeferred<ImageData>) {
        gpuReadbacks += ReadbackTexture(texture, deferred)
    }

    /** Copies and maps what was asked to be read back with commands of their own, in a frame that draws nothing. */
    private suspend fun readBackAlone() {
        if (gpuReadbacks.isEmpty()) return
        val encoder = device.createCommandEncoder()
        try {
            copyReadbacks(encoder)
            val commands = encoder.finish()
            device.queue.submit(listOf(commands))
            commands.close()
            mapReadbacks()
        } catch (failed: Exception) {
            // Told to each caller, and tried no more: a readback that failed once is not copied again every frame.
            failReadbacks(failed)
            throw failed
        } finally {
            encoder.close()
        }
    }

    private fun copyReadbacks(encoder: GPUCommandEncoder) {
        gpuReadbacks.filterIsInstance<ReadbackStorageBuffer>().forEach { readback ->
            val gpuBuf = readback.storage.gpuBuffer as GpuBufferWgpu?
            if (gpuBuf == null) {
                readback.deferred.completeExceptionally(IllegalStateException("Failed reading buffer"))
            } else {
                val size = readback.resultBuffer.limit.toLong() * 4
                val mapBuffer = device.createBuffer(
                    BufferDescriptor(
                        label = "storage-buffer-readback",
                        size = size.toULong(),
                        usage = setOf(GPUBufferUsage.MapRead, GPUBufferUsage.CopyDst)
                    )
                )
                encoder.copyBufferToBuffer(gpuBuf.buffer, 0uL, mapBuffer, 0uL, size.toULong())
                readback.mapBuffer = mapBuffer
            }
        }

        gpuReadbacks.filterIsInstance<ReadbackTexture>().forEach { readback ->
            val gpuTex = readback.texture.gpuTexture as WgpuTextureResource?
            if (gpuTex == null || readback.texture.format.isF16) {
                readback.deferred.completeExceptionally(IllegalStateException("Failed reading texture"))
            } else {
                val format = readback.texture.format
                val size = paddedRow(format.pxSize * gpuTex.width).toLong() * gpuTex.height * gpuTex.depth
                val mapBuffer = device.createBuffer(
                    BufferDescriptor(
                        label = "texture-readback",
                        size = size.toULong(),
                        usage = setOf(GPUBufferUsage.MapRead, GPUBufferUsage.CopyDst)
                    )
                )
                encoder.copyTextureToBuffer(
                    source = TexelCopyTextureInfo(gpuTex.gpuTexture),
                    destination = TexelCopyBufferInfo(
                        buffer = mapBuffer,
                        // A copy's rows are a whole number of 256 bytes apart (COPY_BYTES_PER_ROW_ALIGNMENT).
                        bytesPerRow = paddedRow(format.pxSize * gpuTex.width).toUInt(),
                        rowsPerImage = gpuTex.height.toUInt()
                    ),
                    copySize = Extent3D(gpuTex.width.toUInt(), gpuTex.height.toUInt(), gpuTex.depth.toUInt())
                )
                readback.mapBuffer = mapBuffer
            }
        }
    }

    private suspend fun mapReadbacks() {
        gpuReadbacks.filterIsInstance<ReadbackStorageBuffer>().filter { it.mapBuffer != null }.forEach { readback ->
            val mapBuffer = readback.mapBuffer!!
            waitingMaps++
            mapBuffer.mapAsync(setOf(GPUMapMode.Read)).onSuccess {
                readMapped(mapBuffer, readback.deferred) {
                mapBuffer.getMappedRange()
                    .writeInto(readback.resultBuffer)
                mapBuffer.unmap()
                mapBuffer.close()
                readback.deferred.complete(Unit)
                }
            }.onFailure { failed -> mapFailed(mapBuffer, readback.deferred, failed) }
        }

        gpuReadbacks.filterIsInstance<ReadbackTexture>().filter { it.mapBuffer != null }.forEach { readback ->
            val mapBuffer = readback.mapBuffer!!
            waitingMaps++
            mapBuffer.mapAsync(setOf(GPUMapMode.Read)).onSuccess {
                readMapped(mapBuffer, readback.deferred) {
                val gpuTex = readback.texture.gpuTexture as WgpuTextureResource
                val format = readback.texture.format
                val dst = ImageData.createBuffer(format, gpuTex.width, gpuTex.height, gpuTex.depth)
                val row = format.pxSize * gpuTex.width
                val padded = paddedRow(row)
                if (padded == row) {
                    mapBuffer.getMappedRange().writeInto(dst)
                } else {
                    // The rows as copied, each padded, taken without their padding.
                    val rows = gpuTex.height * gpuTex.depth
                    val bytes = dst as? Uint8Buffer
                    if (bytes == null) {
                        mapBuffer.unmap()
                        mapBuffer.close()
                        readback.deferred.completeExceptionally(IllegalStateException("Only 8-bit textures are read back with padded rows"))
                        return@readMapped
                    }
                    mapBuffer.getMappedRange().writeRowsInto(bytes, row, padded, rows)
                }
                mapBuffer.unmap()
                mapBuffer.close()
                // An id of its own, not one hashed of every byte read back: that held the render thread as long as a copy.
                val id = UniqueId.nextId("readback")
                when (readback.texture) {
                    is Texture1d -> readback.deferred.complete(BufferedImageData1d(dst, gpuTex.width, format, id))
                    is Texture2d -> readback.deferred.complete(BufferedImageData2d(dst, gpuTex.width, gpuTex.height, format, id))
                    is Texture3d -> readback.deferred.complete(BufferedImageData3d(dst, gpuTex.width, gpuTex.height, gpuTex.depth, format, id))
                    else -> readback.deferred.completeExceptionally(IllegalArgumentException("Unsupported texture type"))
                }
                }
            }.onFailure { failed -> mapFailed(mapBuffer, readback.deferred, failed) }
        }

        gpuReadbacks.clear()
    }

    /**
     * Reads a mapped buffer with [read], which lets it go and completes [deferred]; where reading it fails, the buffer is
     * let go all the same and the caller waiting on [deferred] told why, never left waiting.
     */
    private inline fun readMapped(mapBuffer: GPUBuffer, deferred: CompletableDeferred<*>, read: () -> Unit) {
        try {
            read()
        } catch (failed: Exception) {
            runCatching { mapBuffer.unmap() }
            runCatching { mapBuffer.close() }
            deferred.completeExceptionally(IllegalStateException("What the GPU mapped could not be read back", failed))
        }
    }

    /**
     * Every readback asked for, failed as [failed]: each map buffer let go and each caller told why, and none tried again.
     */
    protected fun failReadbacks(failed: Throwable) {
        gpuReadbacks.forEach { readback ->
            readback.mapBuffer?.let { runCatching { it.close() } }
            readback.deferred.completeExceptionally(failed)
        }
        gpuReadbacks.clear()
    }

    /** A map that failed: its buffer let go, and the caller waiting on what it would have read told why. */
    private fun mapFailed(mapBuffer: GPUBuffer, deferred: CompletableDeferred<*>, failed: Throwable) {
        mapBuffer.close()
        deferred.completeExceptionally(IllegalStateException("The GPU did not map what was read back", failed))
    }

    override fun createBuffer(descriptor: GPUBufferDescriptor, info: String?): GpuBufferWgpu {
        return GpuBufferWgpu(device.createBuffer(descriptor), descriptor.size.toLong(), info)
    }

    /** How many times data has been given to the GPU's vertex, index, instance and storage buffers, and how many bytes. */
    var bufferUploads = 0L
        private set
    var bufferUploadBytes = 0L
        private set

    override fun counted(bytes: Long) {
        bufferUploads++
        bufferUploadBytes += bytes
    }

    override fun createTexture(descriptor: GPUTextureDescriptor): WgpuTextureResource {
        return WgpuTextureResource(descriptor, device.createTexture(descriptor))
    }

    /** Something asked to be read back: the buffer it is copied to for mapping, once it is, and its caller's deferred. */
    private interface GpuReadback {
        val mapBuffer: GPUBuffer?
        val deferred: CompletableDeferred<*>
    }

    private class ReadbackStorageBuffer(val storage: GpuBuffer, override val deferred: CompletableDeferred<Unit>, val resultBuffer: Buffer) : GpuReadback {
        override var mapBuffer: GPUBuffer? = null
    }

    /** [bytes] rounded up to the 256 a texture copy's rows must be apart. */
    private fun paddedRow(bytes: Int): Int = (bytes + COPY_ROW_ALIGNMENT - 1) / COPY_ROW_ALIGNMENT * COPY_ROW_ALIGNMENT

    private class ReadbackTexture(val texture: Texture<*>, override val deferred: CompletableDeferred<ImageData>) : GpuReadback {
        override var mapBuffer: GPUBuffer? = null
    }

    data class WebGpuShaderCode(
        val vertexSrc: String,
        val vertexEntryPoint: String,
        val fragmentSrc: String,
        val fragmentEntryPoint: String
    ): ShaderCode {
        override val hash = LongHash {
            this += vertexSrc.hashCode().toLong() shl 32 or fragmentSrc.hashCode().toLong()
        }
    }

    data class WebGpuComputeShaderCode(val computeSrc: String, val computeEntryPoint: String): ComputeShaderCode {
        override val hash = LongHash {
            this += computeSrc
        }
    }

    companion object : BackendProvider {
        override val displayName: String = "wgpu4k"

        // On the desktop: an offscreen texture read back for the headless window subsystem.
        override val isHeadlessCapable: Boolean = true

        override suspend fun createBackend(ctx: KoolContext): Result<RenderBackend> {
            return if (isRenderBackendWgpu4kSupported()) {
                val backend = createRenderBackendWgpu4k(ctx)
                try {
                    backend.initContext()
                    Result.success(backend)
                } catch (e: Exception) {
                    Result.failure(e)
                }
            } else {
                Result.failure(IllegalStateException("WebGPU is not supported by this browser"))
            }
        }
    }
}
/** How many bytes apart the rows of a texture copied to a buffer must be. */
private const val COPY_ROW_ALIGNMENT = 256
