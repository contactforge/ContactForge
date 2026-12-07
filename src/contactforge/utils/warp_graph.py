from collections import defaultdict


class _Workspace:
    deallocate_requires_context_guard = False

    def __init__(self, wp, device, size_classes=False):
        self.wp, self.device = wp, device
        self.size_classes = size_classes
        self.base = wp.get_device_allocator(device)
        self.memory_kind = self.base.memory_kind
        self.buffers = []
        self.free = defaultdict(list)
        self.frozen = False

    def capacity(self, size_in_bytes):
        if self.size_classes and size_in_bytes >= 2**20:
            return 1 << (int(size_in_bytes) - 1).bit_length()
        return size_in_bytes

    def allocate(self, size_in_bytes):
        capacity = self.capacity(size_in_bytes)
        available = self.free[capacity]
        if available:
            return available.pop()
        if self.frozen:
            raise RuntimeError(
                f"Warp graph workspace changed after warmup ({size_in_bytes} bytes); "
                "use PENLAB_DISABLE_CUDA_GRAPH=1 for a dynamic workload"
            )

        if capacity < 2**31:
            shape = (capacity,)
        else:
            row_bytes = 65536
            shape = ((capacity + row_bytes - 1) // row_bytes, row_bytes)
        with self.wp.ScopedAllocator(self.device, self.base):
            buffer = self.wp.empty(shape, dtype=self.wp.uint8, device=self.device)
        self.buffers.append(buffer)
        return buffer.ptr

    def deallocate(self, ptr, size_in_bytes):
        self.free[self.capacity(size_in_bytes)].append(ptr)


class WarpGraph:
    def __init__(self, wp, device, stream, workspace=None):
        self.wp, self.device, self.stream = wp, device, stream

        self.workspace = workspace if workspace is not None else _Workspace(wp, device)
        self.warmed = False
        self.graph = None

    def run(self, function):
        if not self.warmed:
            with self.wp.ScopedAllocator(self.device, self.workspace):
                function()
            self.warmed = True
            return
        if self.graph is None:
            self.workspace.frozen = True
            try:
                with self.wp.ScopedAllocator(self.device, self.workspace):
                    with self.wp.ScopedCapture(stream=self.stream) as capture:
                        function()
            finally:
                self.workspace.frozen = False
            self.graph = capture.graph
        self.wp.capture_launch(self.graph, stream=self.stream)
