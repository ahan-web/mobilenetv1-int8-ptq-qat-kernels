"""Full-subgraph inspection, reused read-only from v1."""
import json
import numpy as np
import tensorflow as tf
from core import ROOT, atomic_json
def inspect_integer(path):
    # Inspect every subgraph, including unused tensors; do not infer INT8 from I/O alone.
    from tensorflow.lite.python import schema_py_generated as schema

    buf = path.read_bytes()
    model = schema.Model.GetRootAsModel(buf, 0)
    type_names = {v: k for k, v in vars(schema.TensorType).items() if isinstance(v, int)}
    op_names = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
    tensor_rows, operator_rows, float_uses = [], [], []
    for sg_index in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_index)
        for ti in range(sg.TensorsLength()):
            tensor = sg.Tensors(ti)
            q = tensor.Quantization()
            scales = [float(q.Scale(i)) for i in range(q.ScaleLength())] if q else []
            zeros = [int(q.ZeroPoint(i)) for i in range(q.ZeroPointLength())] if q else []
            tensor_rows.append({
                "subgraph": sg_index, "index": ti, "name": tensor.Name().decode(),
                "dtype": type_names[tensor.Type()], "shape": tensor.ShapeAsNumpy().tolist(),
                "scale": scales, "zero_point": zeros,
                "quantized_dimension": int(q.QuantizedDimension()) if q else None,
                "unit": "per_channel" if len(scales) > 1 else "per_tensor" if scales else None,
                "zero_points_all_zero": all(z == 0 for z in zeros) if zeros else None,
                "constant_buffer_bytes": int(model.Buffers(tensor.Buffer()).DataLength()),
            })
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            opcode = model.OperatorCodes(op.OpcodeIndex())
            code = max(opcode.BuiltinCode(), opcode.DeprecatedBuiltinCode())
            indices = list(op.InputsAsNumpy()) + list(op.OutputsAsNumpy())
            floats = [int(i) for i in indices if i >= 0 and sg.Tensors(int(i)).Type() in
                      (schema.TensorType.FLOAT16, schema.TensorType.FLOAT32, schema.TensorType.FLOAT64)]
            row = {"subgraph": sg_index, "index": oi, "op": op_names.get(code, str(code)),
                   "float_tensor_indices": floats}
            operator_rows.append(row)
            if floats:
                float_uses.append(row)
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=8)
    interpreter.allocate_tensors()
    io = {}
    for role, details in (("input", interpreter.get_input_details()),
                          ("output", interpreter.get_output_details())):
        io[role] = [{"dtype": np.dtype(d["dtype"]).name, "scale": d["quantization"][0],
                     "zero_point": d["quantization"][1]} for d in details]
    report = {"file": str(path.relative_to(ROOT)), "bytes": len(buf), "io": io,
              "operators": operator_rows, "float_operations": float_uses, "tensors": tensor_rows}
    atomic_json(path.with_suffix(".quantization.json"), report)
    assert not float_uses, float_uses
    assert all(d["dtype"] == "int8" and d["scale"] > 0 for role in io.values() for d in role), io
    assert all(row["op"] != "CUSTOM" for row in operator_rows), operator_rows
    return interpreter, report
