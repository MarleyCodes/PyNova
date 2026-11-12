"""Container-only adapter; caller supplies an already approved ModelNew class."""
import copy

def instantiate(model_class, reference_model, args, kwargs, device, dtype):
    # Preserve real constructor semantics, parameter/buffer registration and names.
    model = model_class(*copy.deepcopy(args), **copy.deepcopy(kwargs)).to(device=device, dtype=dtype)
    expected = reference_model.state_dict()
    model.load_state_dict(copy.deepcopy(expected), strict=True)
    for method in ("named_parameters", "named_buffers"):
        actual = dict(getattr(model, method)())
        wanted = dict(getattr(reference_model, method)())
        if actual.keys() != wanted.keys():
            raise ValueError("ModelNew parameter/buffer registration differs")
        for name in actual:
            if actual[name].shape != wanted[name].shape or actual[name].dtype != wanted[name].dtype:
                raise ValueError("ModelNew state metadata differs")
    return model.eval()

