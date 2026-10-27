"""Static flat-32x4 graph fusions with unchanged trained initializers.

Only B=Rx=1,K=300 is supported. Public observations and output retain the V3
contract. Dead shape/indexing nodes are removed by backward reachability.
"""
import hashlib

import onnx
from onnx import helper

from deployment.prepare_optional_student import freeze_shape, fuse_student

SUPPORTED_TOPOLOGY = "8a0491fcff5d78bec0422af3a2fab3b2d0f7e87c6e3a2d916285940a5c984ad4"


def topology_fingerprint(model):
    """Identify the supported export including constants, but excluding weights."""
    digest = hashlib.sha256()
    for node in model.graph.node:
        digest.update(node.SerializeToString())
    for group in (model.graph.input, model.graph.output):
        for value in group:
            digest.update(value.SerializeToString())
    for tensor in model.graph.initializer:
        digest.update(repr((tensor.name, list(tensor.dims), tensor.data_type)).encode())
    return digest.hexdigest()


def fast_student_graph(source, *, features=True, output=True, project=False,
                       depthwise=False, pointwise=False, executor=False, core=False,
                       rank4=False, gemm=False):
    """Build an ablation candidate; never modify source or trained constants."""
    if topology_fingerprint(source) != SUPPORTED_TOPOLOGY:
        raise ValueError("Unsupported student export topology; revalidate before fusing")
    model = fuse_student(freeze_shape(source))
    nodes = list(model.graph.node)
    if executor or core:
        names = {n.name: n for n in nodes}
        weights = list(names["/stem/Conv"].input[1:])
        for block in range(4):
            for layer in ("depthwise", "expand", "project"):
                weights.extend(names[f"/blocks.{block}/{layer}/Conv"].input[1:])
        weights.extend(names["/head/Conv"].input[1:])
        if not core:
            weights.extend(names["/film_generator/Gemm"].input[1:])
        weights.extend(("alpha", "onnx::Mul_337"))
        del model.graph.node[:]
        if core:
            model.graph.node.extend([
                helper.make_node("StudentFeatures", ["dmrs", "srs", "doppler"],
                                 ["fast_features", "fast_context"], domain="local.student"),
                helper.make_node("Gemm", ["fast_context", *names["/film_generator/Gemm"].input[1:]],
                                 ["fast_film"], transB=1),
                helper.make_node("StudentCore", ["fast_features", "fast_film", "dmrs", *weights],
                                 [model.graph.output[0].name], domain="local.student", gemm=int(gemm))])
        else:
            model.graph.node.append(helper.make_node(
                "StudentExecutor", ["dmrs", "srs", "doppler", *weights],
                [model.graph.output[0].name], domain="local.student", gemm=int(gemm)))
        onnx.checker.check_model(model)
        return model
    if features:
        nodes.insert(0, helper.make_node(
            "StudentFeatures", ["dmrs", "srs", "doppler"],
            ["fast_features", "fast_context"], domain="local.student"))
        for node in nodes:
            for i, name in enumerate(node.input):
                if name == "/Concat_7_output_0":
                    node.input[i] = "fast_features"
                elif name == "/Concat_8_output_0":
                    node.input[i] = "fast_context"
    for block in range(4):
        name = f"StudentResidualFilm_{block}"
        index = next(i for i, n in enumerate(nodes) if n.name == name)
        old = nodes[index]
        nodes[index] = helper.make_node(
            "StudentFilm", [*old.input[:2], "/film_generator/Gemm_output_0"],
            list(old.output), name=name, block=block, domain="local.student")
        if project:
            conv = next(n for n in nodes if n.name == f"/blocks.{block}/project/Conv")
            nodes[index] = helper.make_node(
                "StudentProject", [*conv.input, old.input[0], "/film_generator/Gemm_output_0"],
                list(old.output), name=name, block=block, domain="local.student")
        if depthwise:
            conv = next(n for n in nodes if n.name == f"/blocks.{block}/depthwise/Conv")
            relu = next(n for n in nodes if n.name == f"/blocks.{block}/Relu")
            nodes[nodes.index(relu)] = helper.make_node(
                "StudentDepthwise", list(conv.input), list(relu.output),
                domain="local.student", dilation=2**block)
    if output:
        nodes.append(helper.make_node(
            "StudentOutput", ["/head/Conv_output_0", "dmrs", "alpha", "onnx::Mul_337"],
            ["fast_channel"], domain="local.student"))
        old_output = model.graph.output[0].name
        # Keep the public output name while replacing its producer.
        nodes = [n for n in nodes if old_output not in n.output]
        nodes[-1].output[0] = old_output
    if pointwise:
        replacements = {}
        removed = set()
        for node in nodes:
            if node.op_type != "Conv" or "depthwise" in node.name:
                continue
            activation = next((n for n in nodes if n.op_type == "Relu" and n.input[0] == node.output[0]), None)
            end = activation if activation is not None else node
            if activation is not None:
                removed.add(node.name)
            replacements[end.name] = helper.make_node(
                "StudentPointwise", list(node.input), list(end.output),
                name=end.name, domain="local.student", relu=int(activation is not None))
        nodes = [replacements.get(n.name, n) for n in nodes if n.name not in removed]
    needed = {v.name for v in model.graph.output}
    kept = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    del model.graph.value_info[:]
    if rank4:
        if depthwise or pointwise or project or not features or not output:
            raise ValueError("Rank4 requires standard Conv and fused boundaries")
        initializers = {t.name: t for t in model.graph.initializer}
        from onnx import numpy_helper
        import numpy as np
        model.graph.initializer.append(numpy_helper.from_array(np.array([2], np.int64), "fast_axis2"))
        rewritten = []
        for node in model.graph.node:
            if node.name == "/stem/Conv":
                rewritten.append(helper.make_node("Unsqueeze", ["fast_features", "fast_axis2"], ["fast_features4"]))
                node.input[0] = "fast_features4"
            if node.op_type == "Conv":
                weight = initializers[node.input[1]]
                old = list(weight.dims)
                del weight.dims[:]
                weight.dims.extend([old[0], old[1], 1, old[2]])
                for attr in node.attribute:
                    if attr.name in ("dilations", "kernel_shape", "strides"):
                        value = list(attr.ints)
                        del attr.ints[:]
                        attr.ints.extend([1, *value])
                    elif attr.name == "pads":
                        value = list(attr.ints)
                        del attr.ints[:]
                        attr.ints.extend([0, value[0], 0, value[1]])
            rewritten.append(node)
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
    onnx.checker.check_model(model)
    if not rank4 and [t.SerializeToString() for t in model.graph.initializer] != [
            t.SerializeToString() for t in source.graph.initializer]:
        raise ValueError("Trained initializers changed")
    return model
