package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.util.logW
import ffi.LibraryLoader
import ffi.NativeAddress
import io.ygdrasil.webgpu.Adapter
import io.ygdrasil.webgpu.NativeSurface
import io.ygdrasil.webgpu.WGPU
import io.ygdrasil.webgpu.WGPU.Companion.createInstance
import io.ygdrasil.wgpu.WGPUSurface
import java.lang.foreign.MemorySegment
import kotlin.concurrent.thread

/**
 * The wgpu library loaded, its instance made and the machine's adapters looked at once, on a thread of their own as
 * the application starts: the first context made on a surface then finds the library, the instance and the drivers
 * ready, where it spent most of its time on them. The adapter found is kept for the surface, which asks for its own only
 * where it cannot present with that one. The device is made by the context on its own thread: wgpu4k keeps a device's
 * callbacks in memory only the thread that made it may touch, and a device made here broke the first context made.
 */
object WgpuAhead {
    @Volatile private var started: Thread? = null
    @Volatile private var made: WGPU? = null
    @Volatile private var found: Adapter? = null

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
                found = wgpu.requestAdapter(NativeSurface(WGPUSurface(NativeAddress(MemorySegment.NULL))))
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
    internal fun takeAdapter(): Adapter? = found.also { found = null }
}
