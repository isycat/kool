package de.fabmax.kool.pipeline.backend.wgpu

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle

/**
 * wgpu's own count of the objects it holds, by kind, as wgpuGenerateReport tells it: what a leak of command buffers,
 * buffers or bind groups shows in, where the driver's memory grows and kool's counts of buffers and textures do not.
 */
object WgpuReport {
    /** The instance asked: the one the backend made. */
    internal var instance: MemorySegment? = null

    // The kinds in the order WGPUGlobalReport holds them: surfaces, then the hub's.
    private val kinds = listOf(
        "surfaces", "adapters", "devices", "queues", "pipeline layouts", "shader modules", "bind group layouts",
        "bind groups", "command buffers", "render bundles", "render pipelines", "compute pipelines", "pipeline caches",
        "query sets", "buffers", "textures", "texture views", "samplers",
    )

    // Each kind's report: allocated, kept from the user, released from the user, element size; each a size_t.
    private const val FIELDS = 4

    private val generate: MethodHandle? by lazy {
        SymbolLookup.loaderLookup().find("wgpuGenerateReport").map {
            Linker.nativeLinker().downcallHandle(it, FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.ADDRESS))
        }.orElse(null)
    }

    /** How many objects of each kind wgpu holds now, the kinds it holds none of left out; empty where it can't say. */
    fun held(): Map<String, Long> {
        val made = instance ?: return emptyMap()
        val call = generate ?: return emptyMap()
        Arena.ofConfined().use { arena ->
            val size = ValueLayout.JAVA_LONG.byteSize()
            val report = arena.allocate(kinds.size * FIELDS * size)
            call.invokeWithArguments(made, report)
            return kinds.withIndex()
                .associate { (i, kind) -> kind to report.get(ValueLayout.JAVA_LONG, i * FIELDS * size) }
                .filterValues { it > 0 }
        }
    }
    private val memoryHeld: MethodHandle? by lazy {
        SymbolLookup.loaderLookup().find("wgpuDittoMemoryHeld").map {
            Linker.nativeLinker().downcallHandle(it, FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
        }.orElse(null)
    }

    /**
     * The GPU memory wgpu itself holds now, by memory type: each type wgpu allocated in, with its Vulkan property flags,
     * the bytes and allocations held and the bytes its buffers and textures take of them; and how many command
     * encoders it made, each with its own pool of the driver's memory for commands. Null where the library can't say,
     * and [memoryUntold] says why.
     */
    fun memory(): GpuMemory? = read().first

    /** Why [memory] is null: no Vulkan backend, a library without the count, or one older than this kool. */
    fun memoryUntold(): String? = read().second

    /**
     * How the wgpu library differs from the one this kool reads, or null where it is that one: one without the count,
     * or one writing another number of them, was built from other patches than kool's.
     */
    fun libraryDiffers(): String? = read().second?.takeUnless { it == NO_VULKAN }

    private fun read(): Pair<GpuMemory?, String?> {
        val call = memoryHeld ?: return null to "the wgpu library has no wgpuDittoMemoryHeld"
        Arena.ofConfined().use { arena ->
            val size = ValueLayout.JAVA_LONG.byteSize()
            // Room for more than it is read for, so a library that writes another number of them says so.
            val numbers = arena.allocate(2L * MEMORY_NUMBERS * size)
            val written = (call.invokeWithArguments(numbers, 2L * MEMORY_NUMBERS) as Long).toInt()
            if (written == 0) return null to NO_VULKAN
            if (written != MEMORY_NUMBERS) {
                return null to "the wgpu library wrote $written numbers where kool reads $MEMORY_NUMBERS: it was built " +
                    "from other patches than this kool's (tools/wgpu, tools/wgpu-native)"
            }
            val types = (0 until MEMORY_TYPES).map { type ->
                val at = type * TYPE_NUMBERS
                GpuMemory.Type(
                    type,
                    numbers.getAtIndex(ValueLayout.JAVA_LONG, at.toLong()).toInt(),
                    numbers.getAtIndex(ValueLayout.JAVA_LONG, at + 1L),
                    numbers.getAtIndex(ValueLayout.JAVA_LONG, at + 2L),
                    numbers.getAtIndex(ValueLayout.JAVA_LONG, at + 3L),
                )
            }.filter { it.allocations > 0 }
            return GpuMemory(types, numbers.getAtIndex(ValueLayout.JAVA_LONG, MEMORY_NUMBERS - 1L)) to null
        }
    }

    // Vulkan's most memory types, and each one's numbers: its flags, bytes, allocations and bytes used; the encoders
    // after them all.
    private const val MEMORY_TYPES = 32
    private const val NO_VULKAN = "wgpu has no Vulkan backend here"
    private const val TYPE_NUMBERS = 4
    private const val MEMORY_NUMBERS = MEMORY_TYPES * TYPE_NUMBERS + 1
}

/** What wgpu holds of GPU memory ([WgpuReport.memory]): by memory type, and the command encoders it made. */
class GpuMemory(val types: List<Type>, val encoders: Long) {
    /**
     * A memory type's [index], its Vulkan property [flags], the [bytes] and [allocations] wgpu holds in it, and the
     * bytes of them its buffers and textures take ([used]): the rest is what wgpu's allocator holds beyond them.
     */
    class Type(val index: Int, val flags: Int, val bytes: Long, val allocations: Long, val used: Long) {
        /** Whether the CPU can reach it: memory in the process's own address space, as the driver maps it. */
        val hostVisible: Boolean get() = flags and HOST_VISIBLE != 0

        /** Whether it is the GPU's own. */
        val deviceLocal: Boolean get() = flags and DEVICE_LOCAL != 0
    }

    private companion object {
        // VkMemoryPropertyFlagBits.
        const val DEVICE_LOCAL = 1
        const val HOST_VISIBLE = 2
    }
}
