package de.fabmax.kool.pipeline.backend.wgpu

import de.fabmax.kool.util.logW
import ffi.LibraryLoader
import ffi.NativeAddress
import io.ygdrasil.webgpu.NativeSurface
import io.ygdrasil.webgpu.WGPU
import io.ygdrasil.webgpu.WGPU.Companion.createInstance
import io.ygdrasil.wgpu.WGPUSurface
import java.lang.foreign.MemorySegment
import kotlin.concurrent.thread

/**
 * The wgpu library loaded, its instance made and the machine's adapters looked at once, on a thread of their own as
 * the application starts: the first context made on a surface then finds the library, the instance and the drivers
 * ready, where it spent most of its time on them. Nothing is chosen ahead: the context still asks for the adapter its
 * surface presents with.
 */
object WgpuAhead {
    @Volatile private var started: Thread? = null
    @Volatile private var made: WGPU? = null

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
                // Asked once, its answer let go: what it loads (the drivers) stays loaded for the surface's own ask.
                wgpu.requestAdapter(NativeSurface(WGPUSurface(NativeAddress(MemorySegment.NULL))))?.close()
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
}
