"""Static (never executing) workload classification for Dr. Kernel Model.forward.

Self-contained approximation of the earlier inline pynova_static_taxonomy_v2
experiment. Labels are heuristic curation aids, not correctness evidence.
"""
import ast
from functools import lru_cache

VERSION = "pynova_static_taxonomy_v2_port_1"

PRIORITY = (
    "attention", "convolution", "matrix", "normalization", "softmax",
    "pooling", "scan", "reduction", "embedding", "layout_indexing", "elementwise"
)

OPS = {
    "attention": {"scaled_dot_product_attention", "multiheadattention",
                  "multi_head_attention_forward", "flash_attn_func",
                  "flash_attn_varlen_func", "attention"},
    "convolution": {"conv1d", "conv2d", "conv3d", "conv_transpose1d",
                    "conv_transpose2d", "conv_transpose3d", "convolution"},
    "matrix": {"matmul", "mm", "bmm", "addmm", "baddbmm", "einsum",
               "linear", "bilinear", "linalg_matmul"},
    "normalization": {"layer_norm", "layernorm", "batch_norm", "batchnorm1d",
                      "batchnorm2d", "batchnorm3d", "group_norm", "groupnorm",
                      "instance_norm", "instancenorm1d", "instancenorm2d",
                      "instancenorm3d", "rms_norm", "rmsnorm", "normalize",
                      "cosine_similarity", "local_response_norm"},
    "softmax": {"softmax", "log_softmax", "softmin", "softmax2d"},
    "pooling": {"avg_pool1d", "avg_pool2d", "avg_pool3d", "avgpool1d", "avgpool2d", "avgpool3d",
                "max_pool1d", "max_pool2d", "max_pool3d", "maxpool1d", "maxpool2d", "maxpool3d",
                "adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d",
                "adaptiveavgpool1d", "adaptiveavgpool2d", "adaptiveavgpool3d",
                "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
                "adaptivemaxpool1d", "adaptivemaxpool2d", "adaptivemaxpool3d"},
    "scan": {"cumsum", "cumprod", "cummax", "cummin", "logcumsumexp"},
    "reduction": {"sum", "mean", "min", "max", "amax", "amin", "argmax",
                  "argmin", "prod", "all", "any", "var", "std",
                  "var_mean", "std_mean", "topk", "median", "nanmean",
                  "count_nonzero", "logsumexp", "norm", "vector_norm"},
    "embedding": {"embedding", "embedding_bag", "embeddingbag"},
    "layout_indexing": {"reshape", "view", "permute", "transpose", "t",
                        "flatten", "unflatten", "contiguous", "unsqueeze",
                        "squeeze", "cat", "concat", "stack", "split",
                        "chunk", "unbind", "gather", "scatter", "scatter_add",
                        "index_select", "index_add", "index_copy", "roll",
                        "repeat", "repeat_interleave", "expand", "expand_as",
                        "narrow", "select", "flip", "pad", "as_strided",
                        "masked_select", "masked_fill", "take", "tile",
                        "pixel_shuffle", "pixel_unshuffle"},
    "elementwise": {"add", "sub", "mul", "multiply", "div", "true_divide",
                    "pow", "exp", "exp2", "expm1", "log", "log1p", "log2",
                    "sigmoid", "silu", "relu", "relu6", "gelu", "tanh",
                    "sin", "cos", "tan", "sinh", "cosh", "sinusoidal",
                    "softplus", "leaky_relu", "elu", "selu", "hardswish",
                    "sqrt", "rsqrt", "abs", "absolute", "sign", "neg",
                    "ceil", "floor", "round", "trunc", "clamp", "clip",
                    "maximum", "minimum", "remainder", "fmod", "where",
                    "isnan", "isinf", "isfinite", "nan_to_num", "erf",
                    "lt", "le", "gt", "ge", "eq", "ne",
                    "bitwise_and", "bitwise_or", "bitwise_xor"}
}


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return (base + "." if base else "") + node.attr
    return None


def aliases(tree):
    mapping = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mapping[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                mapping[alias.asname or alias.name] = node.module + "." + alias.name
    return mapping


def resolve(name, imports):
    if not name:
        return ""
    head, _, tail = name.partition(".")
    return imports.get(head, head) + ("." + tail if tail else "")


@lru_cache(maxsize=12000)
def classify_reference(source):
    if not isinstance(source, str) or not source:
        return dict(primary="unclassified", labels=[], version=VERSION)
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return dict(primary="unclassified", labels=[], version=VERSION)

    model = next((node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "Model"), None)
    if model is None:
        return dict(primary="unclassified", labels=[], version=VERSION)
    init = next((n for n in model.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == "__init__"), None)
    forward = next((n for n in model.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == "forward"), None)
    if forward is None:
        return dict(primary="unclassified", labels=[], version=VERSION)

    imported = aliases(tree)
    attr_ops = {}
    if init is not None:
        for node in ast.walk(init):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                name = resolve(dotted(node.value.func), imported)
                for target in targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                        attr_ops[target.attr] = name

    tags = set()
    for node in ast.walk(forward):
        if isinstance(node, ast.Call):
            name = dotted(node.func) or ""
            if name.startswith("self."):
                name = attr_ops.get(name[5:], name)
            op = resolve(name, imported).rsplit(".", 1)[-1].lower()
            for family, supported in OPS.items():
                if op in supported:
                    tags.add(family)
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.MatMult):
                tags.add("matrix")
            else:
                tags.add("elementwise")
        elif isinstance(node, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
            tags.add("elementwise")
        elif isinstance(node, (ast.Subscript,)):
            tags.add("layout_indexing")

    ordered = [f for f in PRIORITY if f in tags]
    return dict(primary=ordered[0] if ordered else "unclassified",
                labels=ordered, version=VERSION)
