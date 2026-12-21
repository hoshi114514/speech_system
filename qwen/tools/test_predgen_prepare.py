#!/usr/bin/env python3
"""CPU structural regressions for independent PredGen graph/build preparation."""
import importlib.util
from pathlib import Path
import unittest

import onnx
from onnx import TensorProto as T, helper as h

spec = importlib.util.spec_from_file_location('prepare_predgen_engine', Path(__file__).with_name('prepare_predgen_engine.py'))
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def graph():
    nodes = [h.make_node('Unsqueeze', ['last_token_ids', 'axes'], ['indices_3d']),
             h.make_node('GatherND', ['hidden', 'indices_3d'], ['gather_nd'], batch_dims=1),
             h.make_node('MatMul', ['gather_nd', 'weights'], ['linear']),
             h.make_node('Cast', ['linear'], ['logits'], to=T.FLOAT)]
    return h.make_model(h.make_graph(nodes, 'fixture',
        [h.make_tensor_value_info('last_token_ids', T.INT64, ['batch', 1])],
        [h.make_tensor_value_info('logits', T.FLOAT, ['batch', 1, 32])],
        value_info=[h.make_tensor_value_info('indices_3d', T.INT64, ['batch', 1, 1]),
                    h.make_tensor_value_info('gather_nd', T.FLOAT16, ['batch', 1, 16]),
                    h.make_tensor_value_info('linear', T.FLOAT16, ['batch', 1, 32])]))


class TestPrepare(unittest.TestCase):
    def test_annotations_only(self):
        model = graph()
        nodes = [n.SerializeToString() for n in model.graph.node]
        self.assertEqual(len(prepare.patch_graph(model)), 5)
        self.assertEqual(nodes, [n.SerializeToString() for n in model.graph.node])
        self.assertEqual(model.graph.input[0].type.tensor_type.shape.dim[1].dim_param, 'predgen_selected')
        self.assertEqual(model.graph.value_info[0].type.tensor_type.shape.dim[2].dim_value, 1)

    def test_reject_wrong_gather(self):
        model = graph()
        model.graph.node[1].attribute[0].i = 0
        with self.assertRaises(ValueError):
            prepare.patch_graph(model)

    def test_reject_already_dynamic(self):
        model = graph()
        prepare.patch_graph(model)
        with self.assertRaises(ValueError):
            prepare.patch_graph(model)

    def test_profile_change_only_first_selection(self):
        line = 'createDims({mBuilderConfig.maxBatchSize, 1}), createDims({mBuilderConfig.maxBatchSize, 1}));'
        fixture = 'before\nbool LLMBuilder::setupVanillaProfiles(\n' + line + '\n' + line + '\nbool LLMBuilder::setupEagleProfiles(\nafter'
        result = prepare.patch_builder(fixture, 9)
        self.assertEqual(result.count(line), 1)
        self.assertIn('createDims({mBuilderConfig.maxBatchSize, 9}));', result)
        self.assertTrue(result.endswith('bool LLMBuilder::setupEagleProfiles(\nafter'))

    def test_reject_changed_sdk(self):
        with self.assertRaises(ValueError):
            prepare.patch_builder('unsupported source', 9)


if __name__ == '__main__':
    unittest.main()
