package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.util.logW
import ffi.LibraryLoader
import ffi.NativeAddress
import io.ygdrasil.webgpu.Adapter
import io.ygdrasil.webgpu.DeviceDescriptor
import io.ygdrasil.webgpu.GPUAdapter
import io.ygdrasil.webgpu.GPUDevice
import io.ygdrasil.webgpu.GPUError
import io.ygdrasil.webgpu.GPUFeatureName
import io.ygdrasil.webgpu.NativeSurface
import io.ygdrasil.webgpu.WGPU
import io.ygdrasil.webgpu.WGPU.Companion.createInstance
import io.ygdrasil.wgpu.WGPUSurface
import kotlinx.coroutines.runBlocking
import java.lang.foreign.MemorySegment
import kotlin.concurrent.thread

/**
 * The wgpu library loaded, its instance made and the machine's adapters looked at once, on a thread of their own as
 * the application starts: the first context made on a surface then finds the library, the instance and the drivers
 * ready, where it spent most of its time on them. The adapter found is kept for the surface, which asks for its own only
 * where it cannot present with that one.
 */
object WgpuAhead {
    @Volatile private var started: Thread? = null
    @Volatile private var made: WGPU? = null
    @Volatile private var found: Adapter? = null
    @Volatile private var device: Pair<GPUDevice, List<GPUFeatureName>>? = null
    @Volatile private var refusedTo: ((GPUError) -> Unit)? = null
    @Volatile private var deviceOf: GPUAdapter? = null

    /** When it was started and when it had made all, on [System.nanoTime]'s clock; 0 until then. */
    @Volatile var startedAt = 0L
        private set

    @Volatile var madeAt = 0L
        private set

    /** Starts it, once: called as early as the application can. */
    @Synchronized
    fun start() {
        if (started != null) return
        startedAt = System.nanoTime()
        started = thread(name = "wgpu ahead", isDaemon = true) {
            runCatching {
                LibraryLoader.load()
                val wgpu = createInstance(backendFromEnv()) ?: return@runCatching
                // Kept for the surface, which takes it where it can present with it: asking again took most of the context's making.
                found = wgpu.requestAdapter(NativeSurface(WGPUSurface(NativeAddress(MemorySegment.NULL))))?.also { adapter ->
                    // The device as the context asks for it, its refusals told to the context once it takes it.
                    val wanted = listOf(GPUFeatureName.RG11B10UfloatRenderable).filter { it in adapter.features }
                    val descriptor = DeviceDescriptor(wanted, onUncapturedError = { error -> refusedTo?.invoke(error) })
                    device = runBlocking { adapter.requestDevice(descriptor) }.getOrNull()?.let { it to wanted }
                }
                made = wgpu
                madeAt = System.nanoTime()
            }.onFailure { logW { "wgpu was not made ready ahead: $it" } }
        }
    }

    /** The instance made ahead, taken once, waiting for it where it is being made; null where none was started or made. */
    @Synchronized
    internal fun take(): WGPU? {
        val maker = started ?: return null
        maker.join()
        return made.also { made = null }
    }

    /** The adapter found ahead, taken once, after [take]; null where none was found or it was taken. */
    @Synchronized
    internal fun takeAdapter(): Adapter? = found.also { deviceOf = it; found = null }

    /**
     * The device made ahead, taken once, where it was made on [adapter], the one taken ([takeAdapter]), with [features]:
     * its refusals told to [refused] from now. Null, and the device let go, where it was not.
     */
    @Synchronized
    internal fun takeDevice(adapter: GPUAdapter, features: List<GPUFeatureName>, refused: (GPUError) -> Unit): GPUDevice? {
        val (made, with) = device ?: return null
        device = null
        if (adapter !== deviceOf || with.toSet() != features.toSet()) {
            made.close()
            return null
        }
        refusedTo = refused
        return made
    }
}
