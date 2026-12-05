"""The five IDS models: Random Forest, DNN, RNN, LSTM and Light GRU (Li-GRU).

Light GRU follows Ravanelli et al., "Light Gated Recurrent Units for Speech Recognition"
(IEEE TETCI 2018): the reset gate is removed, the candidate state uses ReLU, and the
feed-forward projections are batch-normalised. That gives 2 weight blocks per unit
instead of the GRU's 3, so fewer parameters and faster inference.
"""
import keras
from keras import layers, ops
from sklearn.ensemble import RandomForestClassifier

# --- local imports ---
import config as C
# --- end local imports ---


def _head(x, n_classes):
    if n_classes == 2:
        return layers.Dense(1, activation="sigmoid", name="out")(x)
    return layers.Dense(n_classes, activation="softmax", name="out")(x)


def _compile(model, n_classes):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=C.LEARNING_RATE, clipnorm=1.0),
        loss="binary_crossentropy" if n_classes == 2 else "sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dnn(n_features, n_classes):
    inp = keras.Input((n_features,))
    x = inp
    for units in (256, 128, 64):
        x = layers.Dense(units)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.3)(x)
    return _compile(keras.Model(inp, _head(x, n_classes), name="DNN"), n_classes)


def build_rnn(seq_shape, n_classes):
    inp = keras.Input(seq_shape)
    x = layers.SimpleRNN(64, return_sequences=True)(inp)
    x = layers.SimpleRNN(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    return _compile(keras.Model(inp, _head(x, n_classes), name="RNN"), n_classes)


def build_lstm(seq_shape, n_classes):
    inp = keras.Input(seq_shape)
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    return _compile(keras.Model(inp, _head(x, n_classes), name="LSTM"), n_classes)


@keras.saving.register_keras_serializable(package="ids")
class LiGRUCell(layers.Layer):
    """Light GRU cell. Expects inputs already projected to 2*units (W_z x, W_h x), batch-normalised.

    z_t  = sigmoid(BN(W_z x_t) + U_z h_{t-1})
    h~_t = ReLU   (BN(W_h x_t) + U_h h_{t-1})
    h_t  = z_t * h_{t-1} + (1 - z_t) * h~_t
    """

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.state_size = units
        self.output_size = units

    def build(self, input_shape):
        self.recurrent_kernel = self.add_weight(
            shape=(self.units, 2 * self.units), initializer="orthogonal", name="recurrent_kernel")
        self.built = True

    def call(self, inputs, states):
        h = states[0] if isinstance(states, (list, tuple)) else states
        wz, wh = ops.split(inputs, 2, axis=-1)
        uz, uh = ops.split(ops.matmul(h, self.recurrent_kernel), 2, axis=-1)
        z = ops.sigmoid(wz + uz)
        cand = ops.relu(wh + uh)
        h_new = z * h + (1.0 - z) * cand
        return h_new, [h_new]

    def get_config(self):
        return {**super().get_config(), "units": self.units}


def build_light_gru(seq_shape, n_classes, units=64):
    inp = keras.Input(seq_shape)
    x = layers.Dense(2 * units, use_bias=False, name="ligru_input_proj")(inp)  # W_z, W_h for every step
    x = layers.BatchNormalization(name="ligru_bn")(x)
    x = layers.RNN(LiGRUCell(units), name="ligru")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    return _compile(keras.Model(inp, _head(x, n_classes), name="LightGRU"), n_classes)


def build_rf():
    return RandomForestClassifier(n_estimators=C.RF_ESTIMATORS, n_jobs=-1, random_state=C.SEED,
                                  class_weight="balanced_subsample")


SEQUENTIAL = {"RNN": build_rnn, "LSTM": build_lstm, "LightGRU": build_light_gru}
