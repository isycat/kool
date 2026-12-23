package de.fabmax.kool.pipeline.backend

import de.fabmax.kool.platform.KoolWindowJvm

interface RenderBackendJvm : RenderBackend {
    val window: KoolWindowJvm

    /**
     * Whether the GPU device is lost, as when its driver stops: nothing is drawn from then on, and the context is let go
     * ([de.fabmax.kool.closeContext]) for another. False where the backend can't say.
     */
    val isLost: Boolean get() = false

    /** Lets go of what is held for a device that is lost, on the thread that renders. */
    fun letGo() { }
}