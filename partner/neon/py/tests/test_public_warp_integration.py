"""Checks for the public Warp extension contract used by Neon."""

import gc
import unittest
import weakref

from env_setup import update_pythonpath

update_pythonpath()

import neon  # noqa: E402
from neon_test_utils import init_warp_neon, require_gpu  # noqa: E402
from test_05_container import add_operator  # noqa: E402

import warp as wp  # noqa: E402


@require_gpu
class TestPublicWarpIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_warp_neon(module=__name__)

    def test_registration_and_build_options_are_idempotent(self):
        operation = neon.ops.neon_read
        before = wp.get_module_options(__name__)["extra_build_options"].extra_cuda_preamble
        neon.init()
        neon.configure_warp_module(__name__)
        self.assertIs(operation, neon.ops.neon_read)
        self.assertFalse(hasattr(wp, "neon_read"))
        after = wp.get_module_options(__name__)["extra_build_options"].extra_cuda_preamble
        self.assertEqual(before, after)

    def test_counter_rejects_incompatible_arrays(self):
        with self.assertRaises(TypeError):
            neon.Int32Counter(wp.zeros(1, dtype=wp.float32, device="cuda:0"), device="cuda:0")
        with self.assertRaises(ValueError):
            neon.Int32Counter(wp.zeros(2, dtype=wp.int32, device="cuda:0"), device="cuda:0")
        with self.assertRaises(ValueError):
            neon.Int32Counter(wp.zeros(1, dtype=wp.int32, device="cpu"), device="cuda:0")

    def test_distinct_captured_values(self):
        def make_kernel(value):
            @wp.kernel(module="unique", enable_backward=False)
            def read_value(output: wp.array[wp.int32]):
                output[0] = neon.ops.neon_get_x(value)

            neon.configure_warp_module(read_value.module)
            return read_value

        output = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        first = make_kernel(neon.Index_3d(17, 0, 0))
        second = make_kernel(neon.Index_3d(42, 0, 0))
        for kernel, expected in ((first, 17), (second, 42), (first, 17)):
            wp.launch(kernel, dim=1, inputs=[output], device="cuda:0")
            self.assertEqual(output.numpy()[0], expected)

    def test_block_index_field_transport(self):
        @wp.kernel(enable_backward=False)
        def inspect_index(index: neon.block.bIndex, output: wp.array[wp.uint32]):
            output[0] = wp.uint32(neon.ops.neon_get_x(index))
            output[1] = wp.uint32(neon.ops.neon_get_y(index))
            output[2] = wp.uint32(neon.ops.neon_get_z(index))
            output[3] = neon.ops.neon_get_block_id(index)

        output = wp.zeros(4, dtype=wp.uint32, device="cuda:0")
        for coords, block in (((0, 1, 3), 1), ((3, 2, 1), 257), ((1, 3, 2), 4294967294)):
            index = neon.block.bIndex(neon.Index_3d(*coords), block=block)
            wp.launch(inspect_index, dim=1, inputs=[index, output], device="cuda:0")
            self.assertEqual(output.numpy().tolist(), [*coords, block])

    def test_distinct_allocations_and_container_close(self):
        backend = neon.Backend(runtime=neon.Backend.Runtime.stream, dev_idx_list=[0])
        grid = neon.dense.dGrid(backend, neon.Index_3d(1, 1, 3))
        fields = [grid.new_field(cardinality=1, dtype=wp.int32) for _ in range(2)]
        operators = []
        for field, initial in zip(fields, (10, 20), strict=True):
            for z in range(3):
                field.write(idx=neon.Index_3d(0, 0, z), cardinality=0, newValue=initial)
            field.update_device(0)
            operators.append(add_operator(field))
        owner_refs = [weakref.ref(field) for field in fields]
        del fields
        del field
        gc.collect()
        self.assertTrue(all(reference() is not None for reference in owner_refs))
        backend.sync()
        fields = [reference() for reference in owner_refs]
        for operation in operators:
            operation.run(
                stream_idx=0, data_view=neon.DataView.standard(), container_runtime=neon.Container.ContainerRuntime.neon
            )
            # close must retain captures until the queued launch has finished.
            operation.close()
            operation.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                operation.run(
                    stream_idx=0,
                    data_view=neon.DataView.standard(),
                    container_runtime=neon.Container.ContainerRuntime.neon,
                )
        for field, initial in zip(fields, (10, 20), strict=True):
            field.update_host(0)
            backend.sync()
            for z in range(3):
                self.assertEqual(field.read(neon.Index_3d(0, 0, z), 0), initial + z)


if __name__ == "__main__":
    unittest.main()
