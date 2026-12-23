"""mflux builds Z-Image at fixed sizes: give its two classes, and the weight list, the tiny model's sizes. Studio's code is untouched."""
def shrink():
    import dataclasses, inspect
    from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
    from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
    from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition as W
    def defaults(cls, **new):
        f = cls.__init__; names = list(inspect.signature(f).parameters)[1:]; old = list(f.__defaults__); assert len(names) == len(old), (names, old)
        f.__defaults__ = tuple(new.pop(n, o) for n, o in zip(names, old)); assert not new, new
    defaults(ZImageTransformer, dim=192, n_layers=2, n_refiner_layers=1, n_heads=3, cap_feat_dim=128, axes_dims=[16, 24, 24])
    defaults(TextEncoder, hidden_size=128, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=64, intermediate_size=128)
    real = W.get_components; layers = {"transformer": 2, "text_encoder": 3}
    W.get_components = staticmethod(lambda: [dataclasses.replace(c, num_layers=layers.get(c.name, c.num_layers)) for c in real()])
