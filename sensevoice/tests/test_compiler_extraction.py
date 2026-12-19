"""CPU tests for dependency-complete ONNX diagnostic extraction."""
import sys
import unittest
from pathlib import Path

import onnx
from onnx import helper as h, TensorProto as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from diagnose_extract import extract


class ExtractionTests(unittest.TestCase):
    def source(self):
        return h.make_model(h.make_graph([
            h.make_node('Identity', ['weight'], ['alias'], name='outside_alias'),
            h.make_node('Add', ['x','alias'], ['hidden'], name='/block/Add'),
            h.make_node('Relu', ['hidden'], ['y'], name='/next/Relu')], 'test',
            [h.make_tensor_value_info('x',T.FLOAT,[1,'T',2])],
            [h.make_tensor_value_info('y',T.FLOAT,[1,'T',2])],
            [h.make_tensor('weight',T.FLOAT,[2],[1.,2.])]),opset_imports=[h.make_opsetid('',17)])

    def metadata(self):
        return {n:{'dtype':T.FLOAT,'shape':[1,-1,2],'shape_tensor':False}
                for n in ('x','hidden','y')}

    def test_block_includes_constant_alias_without_exposing_weight(self):
        model,report=extract(self.source(),self.metadata(),scopes=['/block/'],output_tensor='hidden')
        self.assertEqual([x.name for x in model.graph.input],['x'])
        self.assertEqual([x.name for x in model.graph.initializer],['weight'])
        self.assertEqual([n.name for n in model.graph.node],['outside_alias','/block/Add'])
        onnx.checker.check_model(model)

    def test_prefix_walks_all_dependencies(self):
        model,report=extract(self.source(),self.metadata(),output_tensor='y')
        self.assertEqual(len(model.graph.node),3)
        self.assertEqual(report['output'],'y')
        self.assertEqual(list(report['inputs']),['x'])

    def test_missing_boundary_metadata_fails(self):
        with self.assertRaises(ValueError):
            extract(self.source(),{},scopes=['/next/'],output_tensor='y')


if __name__=='__main__':unittest.main()
