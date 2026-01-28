#region main idea

'''
IDEAS:

    INDICATORS
    every future will have a set of indicators
    so if we have 10 futures, we will have 10*normalized_units and 10*raw_units
    we can train the model on different time periods

        LIQUIDITY INDICATOR
        fueled by a suite of well-designed macro inputs
        L0Increment on WREPO forward decaying lerp


IN PROGRESS:

    CUSTOM LAYERS

        L0Increment_Preprocess_Layer
        lerp to 0 incremental indicator
        lerps by rate bounded by (0,1)

'''

#endregion

#region setup imports + ML Model
import os
from typing import Sequence, List
import subprocess

DISABLE_GPU = True
if DISABLE_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tensorflow as tf
from tensorflow import keras
import ibapi

def L0Increment_Preprocess(data: List, gamma: float):
    output = [data[0]]
    for i in range(1, len(data)):
        z = output[-1] * gamma
        z += data[i]
        output.append(z)
    return output

@keras.utils.register_keras_serializable(package="custom_layers")
class L0Increment_Preprocess_Layer_Prototype(keras.layers.Layer):
    def __init__(self, kernel_initializer):
        super().__init__()
        self.gamma = self.add_weight(
            name="gamma",
            shape=(),          # scalar
            dtype=tf.float32,
            initializer=kernel_initializer,
            trainable=True
        )

    def call(self, inputs):
        output = [inputs[0]]
        for i in range(1, len(inputs)):
            z = output[-1] * self.gamma
            z += inputs[i]
            output.append(z)
        return output

@keras.utils.register_keras_serializable(package="custom_layers")
class L0Increment_Preprocess_Layer(keras.layers.Layer):
    def __init__( self, 
        kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=1.0, seed=42), stateful=False, 
        **kwargs ):
        
        super().__init__(**kwargs)
        self.stateful = stateful
        self.logit_gamma = self.add_weight(
            name="logit_gamma",
            shape=(),
            dtype=tf.float32,
            initializer=kernel_initializer,
            trainable=True,
        )
        self._state = None

    def build(self, input_shape):
        # input expected: [batch, time, features]
        if self.stateful:
            features = int(input_shape[-1])
            self._state = self.add_weight(
                name="state",
                shape=(features,),
                dtype=self.dtype,
                initializer="zeros",
                trainable=False,
            )
        super().build(input_shape)

    def reset_state(self):
        if self._state is not None:
            self._state.assign(tf.zeros_like(self._state))

    def call(self, inputs):
        def step(prev, curr): return prev * gamma + curr
        gamma = tf.sigmoid(self.logit_gamma)
        x_t = tf.transpose(inputs, [1, 0, 2])

        if self._state is not None: init = tf.broadcast_to(self._state, tf.shape(x_t[0]))
        else: init = x_t[0]

        y_t = tf.scan(step, x_t, initializer=init)
        y = tf.transpose(y_t, [1, 0, 2])

        if self._state is not None: self._state.assign(y[:, -1, :][0])
        return y

@keras.utils.register_keras_serializable(package="custom_layers")
class TestModel(keras.Model):
    def __init__(self, normalized_units, raw_units, ticker_units, dense_input_out, **kwargs):
        super().__init__(**kwargs)

        self.normalized_units = normalized_units
        self.raw_units = raw_units
        self.dense_input_out = dense_input_out
        self.ticker_units = ticker_units

        # this will take in raw_units+normalized_units PER TICKER. 
        self.dense_input_01 = keras.layers.Dense(
            units=(self.normalized_units+self.raw_units)*self.ticker_units, 
            activation=activations.leakyrelu, 
            kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=42)
        )

        self.dense_input_02 = keras.layers.Dense(
            units=self.dense_input_out,
            activation=activations.leakyrelu, 
            kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=42)
        )

        self.dense_output_01 = keras.layers.Dense(
            units=self.dense_input_out,
            activation=activations.sigmoid,
            kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=0.1, seed=42)
        )

# region testing
if os.name == 'posix':
    # tput reset is often faster than the 'reset' command
    subprocess.call(['tput', 'reset']) 
    os.system('cls')

test = L0Increment_Preprocess_Layer(kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=0.25, seed=42))

x0 = tf.expand_dims(tf.cast([[0, 0, 5, 9, 0, 0]], tf.float32), axis=-1)
x1 = tf.expand_dims(
    tf.cast([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]], tf.float32),
    axis=-1,
)
print(x0, "\n\n", test(x0))
print(x1, "\n\n", test(x1))
# endregion end testing

#endregion

#region backtrader setup

#endregion

#region ML Keras

#endregion
