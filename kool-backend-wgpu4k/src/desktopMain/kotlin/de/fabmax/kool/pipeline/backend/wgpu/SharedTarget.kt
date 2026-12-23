package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.math.Vec2i
import de.fabmax.kool.platform.KoolWindowJvm
import de.fabmax.kool.platform.headless.HeadlessWindow
import de.fabmax.kool.platform.headless.SharedFrames
import ffi.NativeAddress
import io.ygdrasil.webgpu.*
import ffi.MemoryAllocator
import io.ygdrasil.wgpu.WGPUCallbackMode_AllowSpontaneous
import io.ygdrasil.wgpu.WGPUQueueWorkDoneCallback
import io.ygdrasil.wgpu.WGPUQueueWorkDoneCallbackInfo
import io.ygdrasil.wgpu.WGPUTexture
import io.ygdrasil.wgpu.wgpuDevicePoll
import io.ygdrasil.wgpu.wgpuQueueOnSubmittedWorkDone
import io.ygdrasil.wgpu.WGPUTextureFormat_RGBA8Unorm
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle

/**
 * The screen pass's target where frames are shared ([de.fabmax.kool.platform.headless.HeadlessWindowSubsystem.sharesFrames]):
 * a ring of pictures whose memory and semaphores wgpu exports (Vulkan, by the patched library's wgpuDittoSharedPicture
 * calls), each drawn into in turn and handed to the interface that shows them ([SharedFrames]). Nothing is read back.
 *
 * A picture is free, drawn into, finished, or shown. The one drawn into is a free one, the one drawn longest ago; else the
 * one finished and never taken, after its own ready signal. There is always one: the interface holds two at most, the
 * one it shows and the one it hands back. Pictures of an earlier size the interface still shows are kept until it lets
 * go of each, then freed on the drawing thread.
 */
internal class SharedTarget(
    private val headless: HeadlessWindow,
    private val device: () -> GPUDevice,
) : SurfaceTarget, SharedFrames {
    override val window: KoolWindowJvm get() = headless

    override val format: GPUTextureFormat = GPUTextureFormat.RGBA8Unorm

    override val supportedAlphaMode: Set<CompositeAlphaMode> = setOf(CompositeAlphaMode.Opaque)

    private enum class State { FREE, DRAWING, FINISHED, SHOWN }

    private inner class Picture(override val width: Int, override val height: Int) : SharedFrames.Picture {
        private val made: MemorySegment = arena.allocate(PICTURE_BYTES)
        val texture: Texture
        override val memorySize: Long

        init {
            val device = device() as Device
            check(Calls.create.invokeWithArguments(device.handler.handler.handler, width, height, WGPUTextureFormat_RGBA8Unorm.toInt(), made) as Boolean) {
                "wgpu could not make a picture to share: it shares them on Vulkan alone"
            }
            texture = Texture(WGPUTexture(NativeAddress(made.get(ValueLayout.ADDRESS, 0))), "shared picture")
            memorySize = made.get(ValueLayout.JAVA_LONG, 8)
        }

        // Guarded by the target's lock.
        var state = State.FREE
        var drawnAt = 0L

        /** The interface signalled its done semaphore, and nothing has waited on it since. */
        var doneOwed = false

        /** Its ready semaphore was signalled, and the interface never waited on it. */
        var readyOwed = false

        /** Taken back from the interface for drawing, and not handed to it since: drawn into next without a hand-over. */
        var held = false

        @Volatile override var retired = false

        override fun takeHandles(): LongArray = Arena.ofConfined().use { local ->
            val out = local.allocate(3L * Long.SIZE_BYTES)
            check(Calls.handles.invokeWithArguments(made, out) as Boolean) { "wgpu gave no handles to a shared picture" }
            LongArray(3) { out.getAtIndex(ValueLayout.JAVA_LONG, it.toLong()) }
        }

        /** Takes it back from the interface for drawing: after its done semaphore, or its own ready one, where owed. */
        fun acquire() {
            if (held) return
            check(!(doneOwed && readyOwed)) { "a shared picture owes two signals" }
            val wait = if (doneOwed) 1 else if (readyOwed) 2 else 0
            check(Calls.acquire.invokeWithArguments(made, wait) as Boolean) { "wgpu could not take a shared picture back" }
            doneOwed = false
            readyOwed = false
            held = true
        }

        fun handOver() {
            check(Calls.release.invokeWithArguments(made) as Boolean) { "wgpu could not hand a shared picture over" }
            held = false
            readyOwed = true
        }

        /** Frees it, on the drawing thread, or once the target is closed on whichever hands it back last. */
        fun free() {
            val waits = (if (doneOwed) 1 else 0) or (if (readyOwed) 2 else 0)
            Calls.free.invokeWithArguments(made, waits)
            texture.close()
        }
    }

    private val arena = Arena.ofShared()
    private val lock = Any()
    private var pictures: List<Picture> = emptyList()
    private val retiredShown = ArrayList<Picture>()
    private val released = ArrayList<Picture>()
    private var drawing: Picture? = null

    @Volatile private var serial = 0L
    override val finished: Long get() = serial

    /** The size frames are drawn at: the window's, as the interface lays the view out ([HeadlessWindow.setSize]). */
    private var configuredSize = headless.framebufferSize

    override fun configure(surfaceConfiguration: SurfaceConfiguration, width: UInt, height: UInt) {
        val size = Vec2i(width.toInt(), height.toInt())
        if (size == configuredSize && pictures.isNotEmpty()) return
        configuredSize = size
        remake()
    }

    private fun remake() {
        val gone = synchronized(lock) {
            val old = pictures
            pictures = emptyList()
            old.forEach { it.retired = true }
            val (shown, rest) = old.partition { it.state == State.SHOWN }
            retiredShown += shown
            rest
        }
        gone.forEach { it.free() }
        val (width, height) = configuredSize
        if (width <= 0 || height <= 0) return
        val made = List(RING) { Picture(width, height) }
        synchronized(lock) { pictures = made }
    }

    override fun acquire(): SurfaceAnswer {
        val gone = synchronized(lock) { released.toList().also { released.clear() } }
        gone.forEach { it.free() }
        if (pictures.isEmpty()) remake()
        val picture = synchronized(lock) {
            (pictures.filter { it.state == State.FREE }.minByOrNull { it.drawnAt } ?: pictures.firstOrNull { it.state == State.FINISHED })
                ?.also { it.state = State.DRAWING }
        } ?: return SurfaceAnswer.STALE
        picture.acquire()
        drawing = picture
        return SurfaceAnswer.GIVEN
    }

    override fun getCurrentTexture(): GPUTexture = checkNotNull(drawing) { "No picture was taken for this frame" }.texture

    override fun discard() {
        val picture = drawing ?: return
        drawing = null
        // Still held: drawn into next as it is, with no hand-over.
        synchronized(lock) { picture.state = State.FREE }
    }

    override suspend fun present() {
        val picture = drawing ?: return
        drawing = null
        // After the frame's own submission, on the same queue.
        picture.handOver()
        gpuTimes?.let { told -> doneTimes.submitted(device() as Device, told) }
        synchronized(lock) {
            // The one finished before and never taken is drawn into next, after its own ready semaphore.
            pictures.forEach { if (it !== picture && it.state == State.FINISHED) it.state = State.FREE }
            picture.state = State.FINISHED
            picture.drawnAt = ++serial
        }
    }

    override fun takeNewer(): SharedFrames.Picture? = synchronized(lock) {
        val newest = pictures.firstOrNull { it.state == State.FINISHED } ?: return null
        newest.state = State.SHOWN
        newest.readyOwed = false
        newest
    }

    override fun release(picture: SharedFrames.Picture) {
        val given = picture as Picture
        synchronized(lock) {
            check(given.state == State.SHOWN) { "a shared picture released that was not shown" }
            given.state = State.FREE
            given.doneOwed = true
            if (!retiredShown.remove(given)) return
            if (!closed) {
                released += given
                return
            }
        }
        given.free()
    }

    @Volatile override var gpuTimes: ((nanos: Long) -> Unit)? = null

    private val timing = lazy { DoneTimes() }
    private val doneTimes by timing

    // Guarded by the lock.
    private var closed = false

    /** Frees every picture but the one the interface shows, which goes once it is handed back ([release]). */
    override fun close() {
        gpuTimes = null
        if (timing.isInitialized()) doneTimes.close()
        val gone = synchronized(lock) {
            closed = true
            pictures.forEach { it.retired = true }
            val (shown, rest) = pictures.partition { it.state == State.SHOWN }
            retiredShown += shown
            pictures = emptyList()
            (rest + released).also { released.clear() }
        }
        gone.forEach { it.free() }
    }

    /**
     * When the GPU finishes each picture's work: wgpu tells it by a callback once the queue's work submitted before it is
     * done, which runs as the device is polled. A thread of its own polls without waiting while pictures are being
     * finished, every [POLL_NANOS], and sleeps while none is: work for each picture drawn, none while nothing is. One
     * callback serves every picture, as the queue finishes its work in the order it was submitted.
     */
    private class DoneTimes {
        private val memory = MemoryAllocator()
        private val submittedAt = java.util.concurrent.ConcurrentLinkedQueue<Long>()
        @Volatile private var told: ((Long) -> Unit)? = null
        @Volatile private var polled: Device? = null
        @Volatile private var closed = false
        private val pending = java.util.concurrent.Semaphore(0)

        private val callback = WGPUQueueWorkDoneCallback.allocate(memory) { _, _, _ ->
            val at = submittedAt.poll()
            if (at != null) told?.invoke(System.nanoTime() - at)
        }
        private val info = WGPUQueueWorkDoneCallbackInfo.allocate(memory).apply {
            mode = WGPUCallbackMode_AllowSpontaneous
            this.callback = this@DoneTimes.callback
            userdata2 = this@DoneTimes.callback.handler
        }

        private val poller = Thread.ofPlatform().daemon().name("kool GPU done").start {
            while (!closed) {
                pending.acquireUninterruptibly()
                pending.release()
                if (closed) break
                polled?.let { wgpuDevicePoll(it.handler, false, null) }
                if (submittedAt.isEmpty()) {
                    pending.drainPermits()
                    // One submitted as the permits went is polled for still.
                    if (submittedAt.isNotEmpty()) pending.release()
                } else {
                    java.util.concurrent.locks.LockSupport.parkNanos(POLL_NANOS)
                }
            }
        }

        /** The picture just handed over was submitted now: [told] its GPU time once the GPU has done it. */
        fun submitted(device: Device, told: (Long) -> Unit) {
            this.told = told
            polled = device
            submittedAt += System.nanoTime()
            wgpuQueueOnSubmittedWorkDone((device.queue as Queue).handler, info)
            pending.release()
        }

        fun close() {
            closed = true
            pending.release()
            poller.join(1000)
            memory.close()
        }

        private companion object {
            const val POLL_NANOS = 250_000L
        }
    }

    /** The patched wgpu library's calls for shared pictures (tools/wgpu-native). */
    private object Calls {
        private fun find(name: String, descriptor: FunctionDescriptor): MethodHandle = Linker.nativeLinker().downcallHandle(
            SymbolLookup.loaderLookup().find(name).orElseThrow {
                IllegalStateException("the wgpu library has no $name: it was built from other patches than this kool's (tools/wgpu, tools/wgpu-native)")
            },
            descriptor,
        )

        val create = find("wgpuDittoSharedPictureCreate", FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS))
        val acquire = find("wgpuDittoSharedPictureAcquire", FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
        val release = find("wgpuDittoSharedPictureRelease", FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS))
        val handles = find("wgpuDittoSharedPictureHandles", FunctionDescriptor.of(ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS, ValueLayout.ADDRESS))
        val free = find("wgpuDittoSharedPictureFree", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
    }

    private companion object {
        /** Pictures taking turns: one drawn into, one shown, one handed back. */
        const val RING = 3

        /** WGPUDittoSharedPicture: its texture, its memory's size and its state, each 8 bytes. */
        const val PICTURE_BYTES = 24L
    }
}
