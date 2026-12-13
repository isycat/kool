package de.fabmax.kool.platform.headless

/**
 * Frames drawn into pictures another graphics API on the same GPU shows ([HeadlessWindowSubsystem.sharesFrames]): an
 * editor's interface, which imports each picture's memory and semaphores once by the platform's handles and shows the
 * newest finished. Nothing is read back. The backend that draws them makes them; the interface is their consumer.
 *
 * The consumer [takeNewer]s the newest picture finished, waits on its ready semaphore once before reading it, and shows
 * it until it takes another; then signals the done semaphore of the one before, once its own work reading it is
 * submitted, and [release]s it.
 */
interface SharedFrames {
    /** How many pictures have been finished so far, from any thread: the consumer sees a new one is there. */
    val finished: Long

    /** The newest picture finished since the last call, the consumer's to show from now; null where none is newer. */
    fun takeNewer(): Picture?

    /** The consumer no longer reads [picture]: it signalled its done semaphore in work it submitted. */
    fun release(picture: Picture)

    /**
     * Told, on a thread of the GPU's, how long the GPU took to finish each picture after its drawing was submitted: the
     * picture's GPU time as a frame rate's readout shows it, measured only while one listens. Null: nothing measured.
     */
    var gpuTimes: ((nanos: Long) -> Unit)?

    interface Picture {
        val width: Int
        val height: Int

        /** The size of the picture's memory in bytes, as the importer gives it. */
        val memorySize: Long

        /** Whether pictures have been made anew since, at another size: this one never comes again once released. */
        val retired: Boolean

        /** New handles to its memory and its ready and done semaphores, in that order: the importer owns each it takes. */
        fun takeHandles(): LongArray
    }
}
