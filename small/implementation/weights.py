"""C/E initial model and BN inspection helpers, using the frozen A origin."""
import hashlib

import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot


def weights_hash(net):
    return hashlib.sha256(b"".join(w.numpy().tobytes() for w in net.weights)).hexdigest()


def assert_original_variables(base, net):
    # QuantizeWrapperV2 owns originals that no longer appear in inner-layer.weights.
    for original in base.weights:
        matches = [weight for weight in net.weights
                   if weight.name == original.name and weight.shape == original.shape]
        assert len(matches) == 1, f"original variable mapping: {original.name}"
        assert np.array_equal(original.numpy(), matches[0].numpy()), f"original value mismatch: {original.name}"
    return len(base.weights)


def candidate(base, group, learning_rate=1e-5):
    if group == "C":
        net = tf.keras.models.clone_model(base)
        net.set_weights(base.get_weights())
    else:
        net = tfmot.quantization.keras.quantize_model(base)
    net.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    assert int(net.optimizer.iterations) == 0
    assert all("device:CPU:0" in w.device for w in net.weights)
    return net
