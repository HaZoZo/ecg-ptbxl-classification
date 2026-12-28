"""All neural-network architectures of the project (Keras functional API).

Every model takes an ECG of shape (1000, 12) (or hand-crafted features for
the feature ANN) and ends with Dense(5, sigmoid): one independent
probability per superclass (multi-label).

Layer names matter:
  - CNN-type models name their last convolution "last_conv" (used by Grad-CAM);
  - the attention model names its attention layer "attention".
"""
import tensorflow as tf

L = tf.keras.layers
N_CLASSES = 5
ECG_SHAPE = (1000, 12)


def _head(x, dense=64, dropout=0.3, name="head"):
    x = L.Dropout(dropout, name=f"{name}_dropout")(x)
    x = L.Dense(dense, activation="relu", name=f"{name}_dense")(x)
    return L.Dense(N_CLASSES, activation="sigmoid", name="output")(x)


def _conv_block(x, filters, kernel, pool=2, name="block"):
    """Conv1D -> BatchNorm -> ReLU -> MaxPool: detects a local pattern, keeps it if
    it appears anywhere nearby (pooling), and halves the time resolution."""
    x = L.Conv1D(filters, kernel, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = L.BatchNormalization(name=f"{name}_bn")(x)
    x = L.ReLU(name=f"{name}_relu")(x)
    if pool:
        x = L.MaxPooling1D(pool, name=f"{name}_pool")(x)
    return x


# --------------------------------------------------------------------- ANN
def ann_features(n_features, units=(256, 128), dropout=0.3, name="ANN_features"):
    """Multi-layer perceptron on the 196 hand-crafted features (same input as the
    classical baseline): isolates the effect of a neural network vs RF/LR."""
    inp = L.Input((n_features,), name="features")
    x = inp
    for i, u in enumerate(units):
        x = L.Dense(u, use_bias=False, name=f"dense{i + 1}")(x)
        x = L.BatchNormalization(name=f"bn{i + 1}")(x)
        x = L.ReLU(name=f"relu{i + 1}")(x)
        x = L.Dropout(dropout, name=f"dropout{i + 1}")(x)
    out = L.Dense(N_CLASSES, activation="sigmoid", name="output")(x)
    return tf.keras.Model(inp, out, name=name)


def ann_raw(input_shape=ECG_SHAPE, units=(256, 128), dropout=0.3, downsample=4, name="ANN_raw"):
    """MLP on the raw signal, flattened. Every input value has its own weight:
    the network has no notion that neighbouring samples are related.
    The signal is first averaged over 4 samples (1000 -> 250 steps) to keep
    the number of weights reasonable (250 x 12 = 3,000 inputs)."""
    inp = L.Input(input_shape, name="ecg")
    x = L.AveragePooling1D(downsample, name="downsample")(inp)
    x = L.Flatten(name="flatten")(x)
    for i, u in enumerate(units):
        x = L.Dense(u, use_bias=False, name=f"dense{i + 1}")(x)
        x = L.BatchNormalization(name=f"bn{i + 1}")(x)
        x = L.ReLU(name=f"relu{i + 1}")(x)
        x = L.Dropout(dropout, name=f"dropout{i + 1}")(x)
    out = L.Dense(N_CLASSES, activation="sigmoid", name="output")(x)
    return tf.keras.Model(inp, out, name=name)


# --------------------------------------------------------------------- CNN
def cnn_1d(input_shape=ECG_SHAPE, filters=(32, 64, 128, 128), kernels=(7, 5, 5, 3),
           dropout=0.3, dense=64, name="CNN_1D"):
    """1-D CNN: small filters slide along time and detect local wave shapes
    (QRS complex, ST segment, T wave) wherever they occur (weight sharing).
    4 blocks: 1000 -> 62 time steps; global average pooling summarises the
    whole recording."""
    inp = L.Input(input_shape, name="ecg")
    x = inp
    n = len(filters)
    for i, (f, k) in enumerate(zip(filters, kernels)):
        last = i == n - 1
        x = L.Conv1D(f, k, padding="same", use_bias=False,
                     name="last_conv" if last else f"block{i + 1}_conv")(x)
        x = L.BatchNormalization(name=f"block{i + 1}_bn")(x)
        x = L.ReLU(name=f"block{i + 1}_relu")(x)
        if not last:
            x = L.MaxPooling1D(2, name=f"block{i + 1}_pool")(x)
    x = L.GlobalAveragePooling1D(name="gap")(x)
    return tf.keras.Model(inp, _head(x, dense, dropout), name=name)


# --------------------------------------------------------------------- RNN family
def recurrent(cell="lstm", input_shape=ECG_SHAPE, units=64, n_layers=2, downsample=4,
              bidirectional=False, dropout=0.3, dense=64, name=None):
    """SimpleRNN / LSTM / GRU reading the ECG step by step.

    The signal is first averaged over 4 samples (100 Hz -> 25 Hz, 1000 -> 250
    steps): 250 steps still contain every heartbeat (QRS ~ 2-3 steps wide) but
    make recurrent training 4x shorter and gradients flow over fewer steps.
    """
    layer = {"rnn": L.SimpleRNN, "lstm": L.LSTM, "gru": L.GRU}[cell]
    name = name or {"rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU"}[cell]
    inp = L.Input(input_shape, name="ecg")
    x = L.AveragePooling1D(downsample, name="downsample")(inp) if downsample > 1 else inp
    for i in range(n_layers):
        seq = i < n_layers - 1
        rec = layer(units, return_sequences=seq, name=f"{cell}{i + 1}")
        x = L.Bidirectional(rec, name=f"bi_{cell}{i + 1}")(x) if bidirectional else rec(x)
    return tf.keras.Model(inp, _head(x, dense, dropout), name=name)


# --------------------------------------------------------------------- CNN-LSTM
def cnn_lstm(input_shape=ECG_SHAPE, filters=(32, 64, 128), kernels=(7, 5, 5), lstm_units=64,
             dropout=0.3, dense=64, name="CNN_LSTM"):
    """Hybrid: convolutions extract local wave shapes and shorten the sequence
    (1000 -> 125 steps), then an LSTM models how these shapes follow each other."""
    inp = L.Input(input_shape, name="ecg")
    x = inp
    for i, (f, k) in enumerate(zip(filters, kernels)):
        x = _conv_block(x, f, k, pool=2, name=f"block{i + 1}")
    x = L.LSTM(lstm_units, name="lstm")(x)
    return tf.keras.Model(inp, _head(x, dense, dropout), name=name)


# --------------------------------------------------------------------- attention
@tf.keras.utils.register_keras_serializable(package="ecg")
class AdditiveAttention(L.Layer):
    """Additive (Bahdanau-style) attention pooling over time.

    score_t = v . tanh(W h_t + b)        (one number per time step)
    alpha   = softmax(score) over time   (weights sum to 1)
    context = sum_t alpha_t h_t          (weighted summary of the sequence)

    Returns [context, alpha]; alpha shows WHICH moments of the ECG the model
    used for its decision.
    """

    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name="W", shape=(d, self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, h):
        score = tf.matmul(tf.tanh(tf.matmul(h, self.W) + self.b), self.v)   # (batch, T, 1)
        alpha = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(alpha * h, axis=1)                          # (batch, d)
        return [context, tf.squeeze(alpha, -1)]

    def compute_output_shape(self, input_shape):
        return [(input_shape[0], input_shape[-1]), (input_shape[0], input_shape[1])]

    def get_config(self):
        return {**super().get_config(), "units": self.units}


def cnn_bilstm_attention(input_shape=ECG_SHAPE, filters=(32, 64), kernels=(7, 5), lstm_units=64,
                         att_units=64, dropout=0.3, dense=64, name="CNN_BiLSTM_Attention"):
    """Convolutions (1000 -> 250 steps) -> bidirectional LSTM -> attention pooling."""
    inp = L.Input(input_shape, name="ecg")
    x = inp
    for i, (f, k) in enumerate(zip(filters, kernels)):
        x = _conv_block(x, f, k, pool=2, name=f"block{i + 1}")
    x = L.Bidirectional(L.LSTM(lstm_units, return_sequences=True), name="bilstm")(x)
    context, _ = AdditiveAttention(att_units, name="attention")(x)
    return tf.keras.Model(inp, _head(context, dense, dropout), name=name)


def attention_weights_model(model, layer_name="attention"):
    """Model returning the attention weights (n, T) of a trained attention model."""
    return tf.keras.Model(model.inputs, model.get_layer(layer_name).output[1])
