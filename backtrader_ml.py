
''' MAIN IDEAS '''
#region main ideas

'''

IDEAS:

    each model can be trained on different time frames, i.e. one model can be trained on 5 minute tickers, etc.

    INDICATORS
        every futures asset ticker will have a set of indicators
        so if we have 10 futures, we will have 10*normalized_units and 10*raw_units
        we can train the model on different time periods

        LIQUIDITY INDICATOR
        fueled by a suite of well-designed macro inputs
        L0Increment on WREPO forward decaying lerp, optimize the decay factor by training it to maximize the correlation coefficient with the S&P500


IN PROGRESS:

    CUSTOM LAYERS

        none


    INDICATORS

        LIQUIDITY INDICATOR

            useful data:
            wrepo for fed reserve increasing reserves
            gold 

            inputs:
            L0Increment(wrepo)
            NormGauss(wrepo)

COMPLETE:

    CUSTOM LAYERS

        L0Increment_Preprocess_Layer
        lerp to 0 incremental indicator
        lerps by trainable rate bounded by (0,1)
        potential future idea: allow weight to be scalable by training variables weighted by other data

        NormalizeGaussian_Preprocess_Layer
        it requires a standard deviation and average calculation on the entire dataset, to be updated as data is collected
        in order to avoid data duplication, the model needs to store non-trainable variables that remember 
        it basically takes a specific data type and normalizes the values according to the value points at which -1stdev and +1stdev occur around the arithmetic mean

        ...
'''

#endregion


''' SETUP & DEFININING MODEL FUNCTIONS '''
#region setup imports + ML Model + Custom Layers + Helper Functions


''' IMPORTS & SETTINGS '''
#region imports & settings
import os
from typing import Sequence, List
import subprocess
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import glob
import matplotlib.pyplot as plt
from ibapi.contract import Contract
import tensorflow as tf
from tensorflow import keras
import ibapi
from fredapi import Fred
from data_utils import (
    build_ticker_specs,
    build_fred_specs,
    series_to_tensor,
    numeric_ffill,
    build_wrepo_updates,
    primary_ts as build_primary_ts,
)
from data_helpers import (
    add_percent_delta_column,
    apply_l0increment,
    build_alignment,
    build_ticker_data,
    build_ticker_chart,
    fetch_daily_mid,
    fetch_fred_series,
    plot_multi_axis,
    save_debug_csvs,
    set_fred_client,
    to_unix_series,
)
from keras import activations

DISABLE_GPU = False
if DISABLE_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _tqdm_write(msg: str) -> None:
    try:
        from tqdm import tqdm
        tqdm.write(msg)
    except Exception:
        print(msg)

fred = Fred(api_key="2c13ce4089e0da54ee3571f63dda5079")
set_fred_client(fred)
#endregion


''' CUSTOM LAYERS '''
# region custom layers
@keras.utils.register_keras_serializable(package="custom_layers")
class L0Increment_Preprocess_Layer(keras.layers.Layer):
    """
    TLDR: Lerps output[t] to 0 at trainable rate bounded by a trainable value := (0, 1) and increments output[t] by input[t].
    For a given data range in form (batch, time, feature), it iterates in the following fashion: per feature, per batch (chronological), per time (chronological).

    output[t] = output[t-1] * sigmoid(logit_gamma) 
    """
    def __init__(self, name, kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=1.0, seed=42), stateful=False, **kwargs):
        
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
class AlignToGrid_Preprocess_Layer(keras.layers.Layer):
    """
    Aligns sparse time-series values onto a target time grid by inserting fill_value
    for missing timestamps and placing observed values at matching target timestamps.
    Expected inputs: (values, timestamps, target_timestamps)
      values: [batch, time, features]
      timestamps: [time] or [batch, time]
      target_timestamps: [target_time] or [batch, target_time]
    """
    def __init__(self, name, fill_value=0.0, **kwargs):
        super().__init__(**kwargs)
        self.base_name = name
        self.fill_value = fill_value

    def call(self, inputs):
        values, timestamps, target_timestamps = inputs
        values = tf.cast(values, tf.float32)
        ts = tf.cast(timestamps, tf.int64)
        tgt = tf.cast(target_timestamps, tf.int64)

        def _align_single(args):
            v, t, grid = args
            idx = tf.searchsorted(grid, t, side="left", out_type=tf.int64)
            idx = tf.clip_by_value(idx, 0, tf.cast(tf.shape(grid)[0] - 1, tf.int64))
            valid = tf.equal(tf.gather(grid, idx), t)
            idx = tf.boolean_mask(idx, valid)
            v = tf.boolean_mask(v, valid)
            out = tf.fill([tf.shape(grid)[0], tf.shape(v)[-1]], tf.cast(self.fill_value, tf.float32))
            if tf.size(idx) == 0:
                return out
            f = tf.range(tf.cast(tf.shape(v)[-1], tf.int64), dtype=tf.int64)
            ii, ff = tf.meshgrid(idx, f, indexing="ij")
            scatter_idx = tf.stack([tf.reshape(ii, [-1]), tf.reshape(ff, [-1])], axis=-1)
            updates = tf.reshape(v, [-1])
            return tf.tensor_scatter_nd_update(out, scatter_idx, updates)

        values_shape = tf.shape(values)
        batch = values_shape[0]

        if ts.shape.rank == 1 and tgt.shape.rank == 1:
            idx = tf.searchsorted(tgt, ts, side="left", out_type=tf.int64)
            idx = tf.clip_by_value(idx, 0, tf.cast(tf.shape(tgt)[0] - 1, tf.int64))
            valid = tf.equal(tf.gather(tgt, idx), ts)
            idx = tf.boolean_mask(idx, valid)
            v = tf.boolean_mask(values, valid, axis=1)
            out = tf.fill([batch, tf.shape(tgt)[0], values_shape[-1]], tf.cast(self.fill_value, tf.float32))
            if tf.size(idx) == 0:
                return out
            b = tf.range(batch, dtype=tf.int64)[:, None, None]
            t = tf.reshape(idx, [1, -1, 1])
            f = tf.range(tf.cast(values_shape[-1], tf.int64), dtype=tf.int64)[None, None, :]
            b = tf.broadcast_to(b, [batch, tf.shape(idx)[0], values_shape[-1]])
            t = tf.broadcast_to(t, [batch, tf.shape(idx)[0], values_shape[-1]])
            f = tf.broadcast_to(f, [batch, tf.shape(idx)[0], values_shape[-1]])
            scatter_idx = tf.stack([tf.reshape(b, [-1]), tf.reshape(t, [-1]), tf.reshape(f, [-1])], axis=-1)
            updates = tf.reshape(v, [-1])
            return tf.tensor_scatter_nd_update(out, scatter_idx, updates)

        return tf.map_fn(_align_single, (values, ts, tgt), fn_output_signature=tf.float32)

@keras.utils.register_keras_serializable(package="custom_layers")
class NormGauss_Preprocess_Layer(keras.layers.Layer):
    """
    Normalizes inputs using a running mean/std over batch+time and clips to [-3, 3].
    Expected input shape: [batch, time, features].
    """
    def __init__(self, name, kernel_initializer="zeros", stateful=False, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.base_name = name
        self.stateful = stateful
        self.eps = eps
        self.avg = None
        self.m2 = None
        self.count = None
        self.last_start = None
        self.last_end = None

    def build(self, input_shape):
        if isinstance(input_shape, (tuple, list)) and len(input_shape) == 2:
            feat_shape = input_shape[0]
        else:
            feat_shape = input_shape
        features = int(feat_shape[-1])
        self.avg = self.add_weight(
            name=self.base_name + "_norm_avg",
            shape=(features,),
            dtype=tf.float32,
            initializer="zeros",
            trainable=False,
        )
        self.m2 = self.add_weight(
            name=self.base_name + "_norm_m2",
            shape=(features,),
            dtype=tf.float32,
            initializer="zeros",
            trainable=False,
        )
        self.count = self.add_weight(
            name=self.base_name + "_norm_count",
            shape=(),
            dtype=tf.float32,
            initializer="zeros",
            trainable=False,
        )
        if self.stateful:
            self.last_start = self.add_weight(
                name=self.base_name + "_norm_last_start",
                shape=(),
                dtype=tf.float32,
                initializer=keras.initializers.Constant(-1e20),
                trainable=False,
            )
            self.last_end = self.add_weight(
                name=self.base_name + "_norm_last_end",
                shape=(),
                dtype=tf.float32,
                initializer=keras.initializers.Constant(-1e20),
                trainable=False,
            )
        super().build(input_shape)

    def reset_state(self):
        if self.avg is not None:
            self.avg.assign(tf.zeros_like(self.avg))
            self.m2.assign(tf.zeros_like(self.m2))
            self.count.assign(0.0)
            if self.last_start is not None:
                self.last_start.assign(-1e20)
                self.last_end.assign(-1e20)

    def call(self, inputs, training=None):
        ts = None
        if isinstance(inputs, (tuple, list)) and len(inputs) == 2:
            x_feat = tf.cast(inputs[0], tf.float32)
            ts = tf.cast(inputs[1], tf.float32)
        else:
            x = tf.cast(inputs, tf.float32)
            if x.shape.rank is not None and x.shape[-1] is not None and x.shape[-1] > 1:
                x_feat = x[..., :-1]
                ts = x[..., -1]
            else:
                x_feat = x

        if self.stateful:
            flat_feat = tf.reshape(x_feat, [-1, tf.shape(x_feat)[-1]])
            if ts is None:
                mask = tf.ones([tf.shape(flat_feat)[0]], dtype=tf.bool)
                batch_count = tf.cast(tf.shape(flat_feat)[0], tf.float32)
                batch_start = self.last_end + 1.0
                batch_end = self.last_end + batch_count
                batch_mean = tf.reduce_mean(flat_feat, axis=0)
                batch_var = tf.math.reduce_variance(flat_feat, axis=0)
            else:
                if ts.shape.rank == 1:
                    ts = tf.broadcast_to(tf.reshape(ts, [1, -1]), [tf.shape(x_feat)[0], tf.shape(x_feat)[1]])
                elif ts.shape.rank == 3:
                    ts = tf.squeeze(ts, axis=-1)
                flat_ts = tf.reshape(ts, [-1])
                mask = flat_ts > self.last_end
                batch_count = tf.reduce_sum(tf.cast(mask, tf.float32))

                def _compute_stats():
                    sel_feat = tf.boolean_mask(flat_feat, mask)
                    sel_ts = tf.boolean_mask(flat_ts, mask)
                    batch_mean = tf.reduce_mean(sel_feat, axis=0)
                    batch_var = tf.math.reduce_variance(sel_feat, axis=0)
                    batch_start = tf.reduce_min(sel_ts)
                    batch_end = tf.reduce_max(sel_ts)
                    return batch_mean, batch_var, batch_start, batch_end

                def _zero_stats():
                    zeros = tf.zeros_like(self.avg)
                    return zeros, zeros, self.last_start, self.last_end

                batch_mean, batch_var, batch_start, batch_end = tf.cond(
                    batch_count > 0, _compute_stats, _zero_stats
                )

            delta = batch_mean - self.avg
            total_count = self.count + batch_count
            new_avg = self.avg + delta * (batch_count / tf.maximum(total_count, 1.0))
            new_m2 = self.m2 + batch_var * batch_count + tf.square(delta) * (
                self.count * batch_count / tf.maximum(total_count, 1.0)
            )

            update_mask = tf.cast(batch_count > 0, tf.float32)
            self.avg.assign(self.avg + update_mask * (new_avg - self.avg))
            self.m2.assign(self.m2 + update_mask * (new_m2 - self.m2))
            self.count.assign(self.count + update_mask * batch_count)
            self.last_start.assign(tf.where(batch_count > 0, batch_start, self.last_start))
            self.last_end.assign(tf.where(batch_count > 0, batch_end, self.last_end))

            var = self.m2 / tf.maximum(self.count, 1.0)
            mean = self.avg
        else:
            mean = tf.reduce_mean(x_feat, axis=[0, 1])
            var = tf.math.reduce_variance(x_feat, axis=[0, 1])

        std = tf.sqrt(var + self.eps)
        y_feat = (x_feat - mean) / std
        y_feat = tf.clip_by_value(y_feat, -3.0, 3.0)
        return y_feat
# endregion


''' CUSTOM MODEL '''
# region custom model
@keras.utils.register_keras_serializable(package="custom_layers")
class TestModel(keras.Model):
    def __init__(self, normalized_units, raw_units, ticker_units, dense_alloc_output, data_multiple, wrepo_l0_granularity="base", **kwargs):
        super().__init__(**kwargs)

        self.normalized_units = normalized_units
        self.raw_units = raw_units
        self.dense_alloc_output = dense_alloc_output
        self.ticker_units = ticker_units
        self.data_multiple = data_multiple
        self.wrepo_l0_granularity = wrepo_l0_granularity

        # this will take in raw_units+normalized_units PER TICKER. 
        self.dense_input_01 = keras.layers.Dense(
            units=(self.normalized_units+self.raw_units)*self.ticker_units*data_multiple, 
            activation=activations.leaky_relu, 
            kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=42)
        )

        self.dense_input_02 = keras.layers.Dense(
            units=(self.normalized_units+self.raw_units)*self.ticker_units*data_multiple,
            activation=activations.leaky_relu, 
            kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=42)
        )

        self.alloc_output = keras.layers.Dense(
            units=self.dense_alloc_output,
            activation=activations.sigmoid,
            kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=0.1, seed=42)
        )

        # preprocessing per series
        self.es_norm = NormGauss_Preprocess_Layer(name="es_norm", stateful=True)
        self.gc_norm = NormGauss_Preprocess_Layer(name="gc_norm", stateful=True)
        self.sofr_norm = NormGauss_Preprocess_Layer(name="sofr_norm", stateful=True)
        self.t10yie_norm = NormGauss_Preprocess_Layer(name="t10yie_norm", stateful=True)
        self.wrepo_align = AlignToGrid_Preprocess_Layer(name="wrepo_align", fill_value=0.0)
        self.wrepo_l0 = L0Increment_Preprocess_Layer(name="wrepo_l0", stateful=True)
        self.es_wrepo_norm = NormGauss_Preprocess_Layer(name="es_wrepo_norm", stateful=True)
        self.es_t10yie_norm = NormGauss_Preprocess_Layer(name="es_t10yie_norm", stateful=True)
        self.gc_wrepo_norm = NormGauss_Preprocess_Layer(name="gc_wrepo_norm", stateful=True)
        self.gc_t10yie_norm = NormGauss_Preprocess_Layer(name="gc_t10yie_norm", stateful=True)
        self.es_gc_norm = NormGauss_Preprocess_Layer(name="es_gc_norm", stateful=True)
        self.rfr_day_count = 360
        self.sharpe_annual_factor = 252.0
        self.loss_history = []
        self.loss_history_ts = []
        self._pending_loss_ts = None
        self.debug_gc_grad = False

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "normalized_units": self.normalized_units,
                "raw_units": self.raw_units,
                "ticker_units": self.ticker_units,
                "dense_alloc_output": self.dense_alloc_output,
                "data_multiple": self.data_multiple,
                "wrepo_l0_granularity": self.wrepo_l0_granularity,
            }
        )
        return config

    def _forward_fill(self, values, mask):
        v_t = tf.transpose(values, [1, 0, 2])
        m_t = tf.transpose(mask, [1, 0, 2])
        init = tf.zeros_like(v_t[0])

        def step(prev, curr):
            v, m = curr
            return tf.where(m > 0, v, prev)

        y_t = tf.scan(step, (v_t, m_t), initializer=init)
        return tf.transpose(y_t, [1, 0, 2])

    def _time_delta(self, values):
        first = values[:, :1, :]
        delta = values[:, 1:, :] - values[:, :-1, :]
        return tf.concat([first, delta], axis=1)

    def _day_floor(self, ts):
        return (ts // 86400) * 86400

    def _unique_sorted(self, ts):
        uniq = tf.unique(ts).y
        return tf.sort(uniq)

    def _safe_divide(self, num, denom, eps=1e-6):
        denom = tf.cast(denom, tf.float32)
        num = tf.cast(num, tf.float32)
        sign = tf.where(denom >= 0, tf.ones_like(denom), -tf.ones_like(denom))
        denom_safe = tf.where(tf.abs(denom) > eps, denom, sign * eps)
        return num / denom_safe

    def _finite_or_zero(self, values):
        return tf.where(tf.math.is_finite(values), values, tf.zeros_like(values))

    def build(self):
        pass

    def call(self, inputs):
        """
        Expected inputs:
          es_vals: [B, T, 1]
          gc_vals: [B, T, 1]
          sofr_vals: [B, T, 1]
          t10yie_vals: [B, T, 1]
          wrepo_vals: [B, W, 1]
          wrepo_ts: [W] or [B, W]
          primary_ts: [T] or [B, T]
        """
        es_vals, gc_vals, sofr_vals, t10yie_vals, wrepo_vals, wrepo_ts, primary_ts = inputs

        es_norm = self.es_norm((es_vals, primary_ts))
        gc_norm = self.gc_norm((gc_vals, primary_ts))
        sofr_norm = self.sofr_norm((sofr_vals, primary_ts))
        t10yie_norm = self.t10yie_norm((t10yie_vals, primary_ts))

        wrepo_aligned = self.wrepo_align((wrepo_vals, wrepo_ts, primary_ts))
        wrepo_mask = self.wrepo_align((tf.ones_like(wrepo_vals), wrepo_ts, primary_ts))
        wrepo_latest = self._forward_fill(wrepo_aligned, wrepo_mask)

        if self.wrepo_l0_granularity == "daily":
            base_ts = primary_ts if primary_ts.shape.rank == 1 else primary_ts[0]
            day_ts = self._unique_sorted(self._day_floor(base_ts))
            wrepo_day_ts = wrepo_ts if wrepo_ts.shape.rank == 1 else wrepo_ts[0]
            wrepo_day_ts = self._day_floor(wrepo_day_ts)
            wrepo_day_aligned = self.wrepo_align((wrepo_vals, wrepo_day_ts, day_ts))
            wrepo_day_mask = self.wrepo_align((tf.ones_like(wrepo_vals), wrepo_day_ts, day_ts))
            wrepo_day_latest = self._forward_fill(wrepo_day_aligned, wrepo_day_mask)
            wrepo_day_delta = self._time_delta(wrepo_day_latest)
            wrepo_l0_daily = self.wrepo_l0(wrepo_day_delta)
            primary_day = self._day_floor(base_ts)
            day_idx = tf.searchsorted(day_ts, primary_day, side="left", out_type=tf.int64)
            wrepo_l0 = tf.gather(wrepo_l0_daily, day_idx, axis=1)
        else:
            wrepo_delta = self._time_delta(wrepo_latest)
            wrepo_l0 = self.wrepo_l0(wrepo_delta)
        es_wrepo = self._safe_divide(es_vals, wrepo_l0)
        es_t10yie = self._safe_divide(es_vals, t10yie_vals)
        es_gc = self._safe_divide(es_vals, gc_vals)
        gc_wrepo = self._safe_divide(gc_vals, wrepo_l0)
        gc_t10yie = self._safe_divide(gc_vals, t10yie_vals)

        es_wrepo = self._finite_or_zero(es_wrepo)
        es_t10yie = self._finite_or_zero(es_t10yie)
        es_gc = self._finite_or_zero(es_gc)
        gc_wrepo = self._finite_or_zero(gc_wrepo)
        gc_t10yie = self._finite_or_zero(gc_t10yie)

        es_wrepo_norm = self.es_wrepo_norm((es_wrepo, primary_ts))
        es_t10yie_norm = self.es_t10yie_norm((es_t10yie, primary_ts))
        es_gc_norm = self.es_gc_norm((es_gc, primary_ts))
        gc_wrepo_norm = self.gc_wrepo_norm((gc_wrepo, primary_ts))
        gc_t10yie_norm = self.gc_t10yie_norm((gc_t10yie, primary_ts))

        x_parts = [
            ("es_norm", es_norm),
            ("es_wrepo_norm", es_wrepo_norm),
            ("es_t10yie_norm", es_t10yie_norm),
            ("es_gc_norm", es_gc_norm),
            ("gc_norm", gc_norm),
            ("gc_wrepo_norm", gc_wrepo_norm),
            ("gc_t10yie_norm", gc_t10yie_norm),
            ("sofr_raw", sofr_vals),
            ("sofr_norm", sofr_norm),
            ("t10yie_norm", t10yie_norm),
        ]
        x = tf.concat([tensor for _, tensor in x_parts], axis=-1)

        if tf.executing_eagerly():
            x_np = x[0].numpy()
            col_names = []
            for name, tensor in x_parts:
                size = tensor.shape[-1]
                if size is None:
                    size = tensor.numpy().shape[-1]
                if size == 1:
                    col_names.append(name)
                else:
                    col_names.extend([f"{name}_{i}" for i in range(int(size))])

            if len(col_names) != x_np.shape[-1]:
                col_names = [f"f{i}" for i in range(x_np.shape[-1])]
            if primary_ts.shape.rank == 1:
                ts_np = primary_ts.numpy()
            else:
                ts_np = primary_ts[0].numpy()
            ts_unix = to_unix_series(pd.Series(ts_np))
            dt = pd.to_datetime(ts_unix, unit="s", utc=True, errors="coerce")
            x_df = pd.DataFrame(x_np, columns=col_names)
            x_df.insert(0, "date_utc", dt)
            #print(x_df.head(10))
            x_df.to_csv("test.csv", index=False)

        x = self.dense_input_01(x)
        x = self.dense_input_02(x)
        return self.alloc_output(x)

    def train_step(self, data):
        sharpe_val = None
        alloc_std = None
        gc_ret_std = None
        es_ret_std = None
        gc_alloc_mean = None
        es_alloc_mean = None
        rfr_alloc_mean = None
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data[0], data[1]
            else:
                x, y = data, None
        else:
            x, y = data, None

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            if tf.executing_eagerly():
                try:
                    alloc_std = float(tf.math.reduce_std(y_pred).numpy())
                except Exception:
                    alloc_std = None
            if y is None:
                es_vals, gc_vals, sofr_vals, _, _, _, primary_ts = x
                es_vals = tf.cast(es_vals, tf.float32)
                gc_vals = tf.cast(gc_vals, tf.float32)
                sofr_vals = tf.cast(sofr_vals, tf.float32)

                es_ret = (es_vals[:, 1:, 0] / es_vals[:, :-1, 0]) - 1.0
                gc_ret = (gc_vals[:, 1:, 0] / gc_vals[:, :-1, 0]) - 1.0
                if tf.executing_eagerly():
                    try:
                        gc_ret_std = float(tf.math.reduce_std(gc_ret).numpy())
                        es_ret_std = float(tf.math.reduce_std(es_ret).numpy())
                    except Exception:
                        pass

                alloc = tf.cast(y_pred[:, :-1, :], tf.float32)
                if alloc_std is None and tf.executing_eagerly():
                    try:
                        alloc_std = float(tf.math.reduce_std(alloc).numpy())
                    except Exception:
                        alloc_std = None
                if tf.executing_eagerly():
                    try:
                        gc_alloc_mean = float(tf.reduce_mean(alloc[:, :, 0]).numpy())
                        es_alloc_mean = float(tf.reduce_mean(alloc[:, :, 1]).numpy())
                        rfr_alloc_mean = float(tf.reduce_mean(alloc[:, :, 2]).numpy())
                    except Exception:
                        pass
                alloc = tf.clip_by_value(alloc, 0.0, 1.0)
                alloc_sum = tf.reduce_sum(alloc, axis=-1, keepdims=True)
                alloc = tf.where(alloc_sum > 0, alloc / alloc_sum, alloc)

                rf = sofr_vals[:, :-1, 0]
                rf = tf.where(rf > 1.0, rf / 100.0, rf)
                if primary_ts.shape.rank == 1:
                    ts = tf.cast(primary_ts, tf.float32)
                else:
                    ts = tf.cast(primary_ts[0], tf.float32)
                dt_days = (ts[1:] - ts[:-1]) / 86400.0
                dt_days = tf.reshape(dt_days, [1, -1])
                rf_period = rf * (dt_days / float(self.rfr_day_count))

                port_ret = (alloc[:, :, 1] * es_ret) + (alloc[:, :, 0] * gc_ret) + (alloc[:, :, 2] * rf_period)
                log_excess = tf.math.log1p(port_ret) - tf.math.log1p(rf_period)
                finite = tf.math.is_finite(log_excess)
                log_excess = tf.boolean_mask(log_excess, finite)
                mean = tf.reduce_mean(log_excess)
                std = tf.math.reduce_std(log_excess)
                sharpe = tf.where(std > 0.0, mean / std * tf.sqrt(float(self.sharpe_annual_factor)), 0.0)
                sharpe_val = sharpe
                loss = -sharpe
            else:
                loss = self.compiled_loss(y, y_pred)
            if self.losses:
                loss += tf.add_n(self.losses)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        if y is not None:
            self.compiled_metrics.update_state(y, y_pred)

        loss_val = float(loss.numpy()) if tf.executing_eagerly() else loss
        self.loss_history.append(loss_val)
        if self._pending_loss_ts is not None:
            self.loss_history_ts.append(self._pending_loss_ts)
            self._pending_loss_ts = None
        if sharpe_val is not None and tf.executing_eagerly():
            try:
                sharpe_val = float(sharpe_val.numpy())
            except Exception:
                sharpe_val = None
        if sharpe_val is not None:
            if not hasattr(self, "sharpe_history"):
                self.sharpe_history = []
            self.sharpe_history.append(sharpe_val)
        results = {m.name: m.result() for m in self.metrics}
        results["loss"] = loss
        if sharpe_val is not None:
            results["sharpe"] = sharpe_val
        if alloc_std is not None:
            results["alloc_std"] = alloc_std
        if self.debug_gc_grad and tf.executing_eagerly():
            _tqdm_write(
                f"[train_debug] gc_ret_std={gc_ret_std} es_ret_std={es_ret_std} "
                f"alloc_mean_gc={gc_alloc_mean} alloc_mean_es={es_alloc_mean} alloc_mean_rfr={rfr_alloc_mean}"
            )
        return results

    def save_versioned(self, model_dir="models", model_prefix="trainml"):
        os.makedirs(model_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = os.path.join(model_dir, f"{model_prefix}_{ts}.keras")
        self.save(path, include_optimizer=True)
        weights_path = os.path.join(model_dir, f"{model_prefix}_{ts}.weights.h5")
        try:
            self.save_weights(weights_path)
        except Exception:
            pass
        return path


# endregion


''' TESTING FUNCTIONS & TOOLS '''
# region testing
if os.name == 'posix':
    # tput reset is often faster than the 'reset' command
    #subprocess.call(['tput', 'reset']) 
    os.system('clear')

'''
test = L0Increment_Preprocess_Layer(kernel_initializer=keras.initializers.RandomNormal(mean=0.5, stddev=0.25, seed=42))

x0 = tf.expand_dims(tf.cast([[0, 0, 5, 9, 0, 0]], tf.float32), axis=-1)
x1 = tf.expand_dims(
    tf.cast([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]], tf.float32),
    axis=-1,
)
print(x0, "\n\n", test(x0))
print(x1, "\n\n", test(x1))'''

'''
ng_stateful = NormGauss_Preprocess_Layer(name="ng_stateful_test", stateful=True)
ng_non_stateful = NormGauss_Preprocess_Layer(name="ng_non_stateful_test", stateful=False)

ng_x0 = tf.cast([[[0, 0], [1, 1], [2, 2], [3, 3]]], tf.float32)
ng_x1 = tf.cast([[[4, 4], [5, 5], [6, 6], [7, 7]]], tf.float32)

ng_y_stateful_x0 = ng_stateful(ng_x0)
ng_y_stateful_x1 = ng_stateful(ng_x1)
ng_y_stateful_x1_repeat = ng_stateful(ng_x1)
ng_y_non_stateful_x0 = ng_non_stateful(ng_x0)
ng_y_non_stateful_x1 = ng_non_stateful(ng_x1)

os.system('clear')

print("NormGauss stateful count:", ng_stateful.count.numpy())
print("NormGauss stateful output x0:\n", ng_y_stateful_x0.numpy())
print("NormGauss stateful output x1:\n", ng_y_stateful_x1.numpy())
print("NormGauss stateful repeat output x1:\n", ng_y_stateful_x1_repeat.numpy())
print("NormGauss non-stateful output x0:\n", ng_y_non_stateful_x0.numpy())
print("NormGauss non-stateful output x1:\n", ng_y_non_stateful_x1.numpy())
'''

def run_main(
    start_date=datetime(2025, 12, 1, tzinfo=timezone.utc),
    end_date=datetime(2025, 12, 5, 23, 59, 59, tzinfo=timezone.utc),
    ticker_specs=None,
    fred_specs=None,
    bar_size="1 hour",
    duration_unit="H",
    include_pct=False,
    client_id_start=3,
    base_prefix="es",
    output_csv=False,
    wrepo_l0_granularity="daily",
    normalized_units=1,
    raw_units=1,
    ticker_units=2,
    dense_alloc_output=3,
    data_multiple=2,
    print_rows=30,
    chart_kwargs=None,
    targets=None,
    model_dir="models",
    model_prefix="trainml",
    load_latest_model=True,
    load_latest_weights_first=True,
):
    if ticker_specs is None:
        ticker_specs = build_ticker_specs()
    if fred_specs is None:
        fred_specs = build_fred_specs()

    if chart_kwargs:
        build_ticker_chart(
            start_date=start_date,
            end_date=end_date,
            ticker_specs=chart_kwargs.get("ticker_specs", ticker_specs),
            fred_specs=chart_kwargs.get("fred_specs", fred_specs),
            bar_size=chart_kwargs.get("bar_size", bar_size),
            duration_unit=chart_kwargs.get("duration_unit", duration_unit),
            filename=chart_kwargs.get("filename", "es_wrepo.png"),
            title=chart_kwargs.get(
                "title",
                "ES (Mar 2026) vs WREPO L0Increment (Dec 1 2025 - Jan 28 2026)",
            ),
            include_pct=chart_kwargs.get("include_pct", include_pct),
            client_id_start=chart_kwargs.get("client_id_start", client_id_start),
            l0_layer_cls=chart_kwargs.get("l0_layer_cls", L0Increment_Preprocess_Layer),
            base_prefix=chart_kwargs.get("base_prefix", base_prefix),
        )

    merged_for_model = build_ticker_data(
        start_date=start_date,
        end_date=end_date,
        ticker_specs=ticker_specs,
        fred_specs=fred_specs,
        bar_size=bar_size,
        duration_unit=duration_unit,
        include_pct=include_pct,
        client_id_start=client_id_start,
        base_prefix=base_prefix,
    )

    if output_csv:
        merged_for_model.to_csv(output_csv, index=False)

    rfr_series = None
    if "sofr" in merged_for_model.columns:
        sofr_vals = pd.Series(merged_for_model["sofr"]).ffill()
        dates = pd.to_datetime(merged_for_model["date_utc"], utc=True, errors="coerce").dt.date
        rfr_series = {}
        for d, val in zip(dates, sofr_vals):
            if pd.notna(d) and pd.notna(val):
                rfr_series[d] = float(val)

    es_vals = series_to_tensor(merged_for_model["es_mid_hl"], tf.float32)
    gc_vals = series_to_tensor(merged_for_model["gc_mid_hl"], tf.float32)
    sofr_vals = series_to_tensor(numeric_ffill(merged_for_model["sofr"]), tf.float32)
    t10yie_vals = series_to_tensor(numeric_ffill(merged_for_model["t10yie"]), tf.float32)

    wrepo_vals, wrepo_ts = build_wrepo_updates(merged_for_model)
    primary_ts = build_primary_ts(merged_for_model)

    os.makedirs(model_dir, exist_ok=True)
    model = None
    if load_latest_model and load_latest_weights_first:
        weight_pattern = os.path.join(model_dir, f"{model_prefix}_*.weights.h5")
        weight_candidates = sorted(glob.glob(weight_pattern))
        if weight_candidates:
            latest_weights = weight_candidates[-1]
            print(f"[model] loading latest weights: {latest_weights}")
            try:
                model = TestModel(
                    normalized_units=normalized_units,
                    raw_units=raw_units,
                    ticker_units=ticker_units,
                    dense_alloc_output=dense_alloc_output,
                    data_multiple=data_multiple,
                    wrepo_l0_granularity=wrepo_l0_granularity,
                )
                _ = model((es_vals, gc_vals, sofr_vals, t10yie_vals, wrepo_vals, wrepo_ts, primary_ts))
                model.load_weights(latest_weights)
            except Exception as exc:
                print(f"[model] load weights failed ({latest_weights}): {exc}")
                model = None
        else:
            print(f"[model] no weights found in {model_dir} for prefix '{model_prefix}'")
    if model is None and load_latest_model:
        pattern = os.path.join(model_dir, f"{model_prefix}_*.keras")
        candidates = sorted(glob.glob(pattern))
        if candidates:
            for path in reversed(candidates):
                print(f"[model] loading latest model: {path}")
                try:
                    model = keras.models.load_model(
                        path,
                        custom_objects={
                            "TestModel": TestModel,
                            "NormGauss_Preprocess_Layer": NormGauss_Preprocess_Layer,
                            "AlignToGrid_Preprocess_Layer": AlignToGrid_Preprocess_Layer,
                            "L0Increment_Preprocess_Layer": L0Increment_Preprocess_Layer,
                        },
                    )
                    break
                except Exception as exc:
                    print(f"[model] load failed ({path}): {exc}")
                    model = None

    if model is None:
        model = TestModel(
            normalized_units=normalized_units,
            raw_units=raw_units,
            ticker_units=ticker_units,
            dense_alloc_output=dense_alloc_output,
            data_multiple=data_multiple,
            wrepo_l0_granularity=wrepo_l0_granularity,
        )
    z = model((es_vals, gc_vals, sofr_vals, t10yie_vals, wrepo_vals, wrepo_ts, primary_ts))

    z_np = z.numpy()
    #os.system("clear")
    print(f"model output: shape={z_np.shape} dtype={z_np.dtype}")
    z_df = pd.DataFrame(z_np.reshape(-1, 3), columns=["Gold Allocation", "S&P Allocation", "RFR Allocation"])
    if print_rows:
        print(z_df.head(int(print_rows)))

    inputs = (es_vals, gc_vals, sofr_vals, t10yie_vals, wrepo_vals, wrepo_ts, primary_ts)
    return {
        "dataframe": merged_for_model,
        "inputs": inputs,
        "targets": targets,
        "model": model,
        "outputs": z,
        "rfr_series": rfr_series,
    }
# endregion end testing

#endregion


''' SETUP BACKTRADER '''
#region backtrader setup

try:
    import backtrader as bt
except ImportError:
    bt = None


def build_cerebro(
    cash=100000.0,
    commission=0.0,
    slippage_perc=None,
    sizer=None,
    tradehistory=False,
):
    if bt is None:
        raise ImportError("backtrader is required for Cerebro setup")
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    if commission is not None:
        cerebro.broker.setcommission(commission=commission)
    if slippage_perc is not None:
        cerebro.broker.set_slippage_perc(slippage_perc)
    if sizer is not None:
        cerebro.addsizer(sizer)

    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn_daily", timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    if tradehistory:
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    return cerebro


def add_csv_data(
    cerebro,
    csv_path,
    dtformat="%Y-%m-%d",
    timeframe=None,
    compression=1,
    fromdate=None,
    todate=None,
):
    if bt is None:
        raise ImportError("backtrader is required for CSV data feeds")
    if timeframe is None:
        timeframe = bt.TimeFrame.Days
    data = bt.feeds.GenericCSVData(
        dataname=csv_path,
        dtformat=dtformat,
        datetime=0,
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5,
        openinterest=-1,
        timeframe=timeframe,
        compression=compression,
        fromdate=fromdate,
        todate=todate,
    )
    cerebro.adddata(data)
    return data


def add_pandas_data(
    cerebro,
    df,
    datetime_col="date_utc",
    price_col="close",
    volume_col="volume",
    alloc_cols=None,
    timeframe=None,
    compression=1,
    name=None,
    override_ohlc=False,
):
    if bt is None:
        raise ImportError("backtrader is required for Pandas data feeds")
    if timeframe is None:
        timeframe = bt.TimeFrame.Days
    if alloc_cols is None:
        alloc_cols = ("alloc_gold", "alloc_sp", "alloc_rfr")
    data_df = df.copy()
    data_df[datetime_col] = pd.to_datetime(data_df[datetime_col], utc=True)
    data_df.set_index(datetime_col, inplace=True)

    if price_col not in data_df.columns:
        raise ValueError(f"price_col '{price_col}' not found in DataFrame")
    if override_ohlc:
        for col in ("open", "high", "low", "close"):
            data_df[col] = data_df[price_col]
    else:
        for col in ("open", "high", "low", "close"):
            if col not in data_df.columns:
                data_df[col] = data_df[price_col]
    if volume_col not in data_df.columns:
        data_df[volume_col] = 0.0
    for col in alloc_cols:
        if col not in data_df.columns:
            data_df[col] = 0.0

    alloc_params = {col: col for col in alloc_cols}

    class _AllocPandas(bt.feeds.PandasData):
        lines = tuple(alloc_cols)
        params = dict(
            **alloc_params,
            datetime=None,
            open="open",
            high="high",
            low="low",
            close="close",
            volume=volume_col,
            openinterest=-1,
        )

    data = _AllocPandas(dataname=data_df, timeframe=timeframe, compression=compression)
    if name is None:
        cerebro.adddata(data)
    else:
        cerebro.adddata(data, name=name)
    return data


def add_multi_pandas_data(cerebro, df, price_map, **kwargs):
    datas = {}
    for name, price_spec in price_map.items():
        feed_kwargs = dict(kwargs)
        if isinstance(price_spec, dict):
            price_col = price_spec.get("price_col")
            if price_col is None:
                raise ValueError(f"price_map entry for {name} requires price_col")
            if "override_ohlc" in price_spec:
                feed_kwargs["override_ohlc"] = price_spec["override_ohlc"]
        else:
            price_col = price_spec
        datas[name] = add_pandas_data(
            cerebro,
            df,
            price_col=price_col,
            name=name,
            **feed_kwargs,
        )
    return datas


def _bar_size_to_bt_timeframe(bar_size):
    if not bar_size:
        return None, 1
    parts = str(bar_size).strip().lower().split()
    if not parts:
        return None, 1
    try:
        count = int(parts[0])
        unit = parts[1] if len(parts) > 1 else ""
    except ValueError:
        count = 1
        unit = parts[0]
    unit = unit.strip()
    if unit.endswith("s"):
        unit = unit[:-1]
    if unit in {"sec", "second"}:
        return bt.TimeFrame.Seconds, max(1, count)
    if unit in {"min", "minute"}:
        return bt.TimeFrame.Minutes, max(1, count)
    if unit in {"hour", "hr"}:
        return bt.TimeFrame.Minutes, max(1, count * 60)
    if unit == "day":
        return bt.TimeFrame.Days, max(1, count)
    if unit == "week":
        return bt.TimeFrame.Weeks, max(1, count)
    if unit == "month":
        return bt.TimeFrame.Months, max(1, count)
    if unit == "year":
        return bt.TimeFrame.Years, max(1, count)
    return None, 1


def _position_value(strategy, data):
    pos = strategy.getposition(data)
    if pos.size == 0:
        return 0.0
    price = float(data.close[0])
    comminfo = strategy.broker.getcommissioninfo(data)
    try:
        return float(comminfo.getvalue(pos, price))
    except Exception:
        return float(pos.size) * price


class MLAllocationStrategy(bt.Strategy):
    params = dict(
        alloc_gold_col="alloc_gold",
        alloc_sp_col="alloc_sp",
        alloc_rfr_col="alloc_rfr",
        alloc_map=None,
        cash_col=None,
        normalize_alloc=True,
        clip_alloc=True,
    )

    def next(self):
        allocs = []
        cash_alloc = None
        if self.p.alloc_map:
            cash_col = self.p.alloc_map.get("cash") or self.p.alloc_map.get("rfr")
            for i, data in enumerate(self.datas):
                key = data._name if data._name else i
                col = self.p.alloc_map.get(key, self.p.alloc_map.get(i))
                if not col:
                    continue
                alloc = float(getattr(data, col)[0])
                if self.p.clip_alloc:
                    alloc = max(0.0, min(1.0, alloc))
                allocs.append((data, alloc))
            if cash_col:
                cash_alloc = float(getattr(self.data, cash_col)[0])
        else:
            alloc = float(getattr(self.data, self.p.alloc_sp_col)[0])
            if self.p.clip_alloc:
                alloc = max(0.0, min(1.0, alloc))
            allocs.append((self.data, alloc))
            if self.p.cash_col:
                cash_alloc = float(getattr(self.data, self.p.cash_col)[0])

        if cash_alloc is not None and self.p.clip_alloc:
            cash_alloc = max(0.0, min(1.0, cash_alloc))

        if self.p.normalize_alloc and (len(allocs) > 1 or cash_alloc is not None):
            total = sum(a for _, a in allocs)
            if cash_alloc is not None:
                total += cash_alloc
            if total > 0:
                allocs = [(d, a / total) for d, a in allocs]
                if cash_alloc is not None:
                    cash_alloc = cash_alloc / total

        for data, alloc in allocs:
            self.order_target_percent(data=data, target=alloc)


class BuyHoldSP_Strategy(bt.Strategy):
    params = dict(
        target=1.0,
        target_data_name=None,
        target_data_idx=0,
        allocation_csv=None,
        debug=False,
        debug_every=1,
        debug_csv=None,
    )

    def __init__(self):
        self._ordered = False
        self._debug_rows = []
        self._target_data = self._resolve_target_data()
        self._alloc_rows = []
        self._alloc_last_date = None
        self._alloc_last_values = {}
        self._alloc_prev_day_values = {}

    def _resolve_target_data(self):
        if self.p.target_data_name:
            for data in self.datas:
                if getattr(data, "_name", None) == self.p.target_data_name:
                    return data
            raise ValueError(f"BuyHoldSP_Strategy: data name '{self.p.target_data_name}' not found")
        idx = int(self.p.target_data_idx)
        if idx < 0 or idx >= len(self.datas):
            raise IndexError(f"BuyHoldSP_Strategy: target_data_idx {idx} out of range")
        return self.datas[idx]

    def _alloc_values_snapshot(self):
        values = {}
        for data in self.datas:
            name = data._name if data._name else f"data{len(values)}"
            values[name] = _position_value(self, data)
        values["cash"] = float(self.broker.getcash())
        return values

    def _flush_alloc_day(self, day, values):
        row = {"date_utc": pd.to_datetime(day, utc=True, errors="coerce")}
        prev = self._alloc_prev_day_values or {}
        for key, val in values.items():
            row[f"{key}_value"] = float(val)
            prev_val = prev.get(key)
            if prev_val is None:
                row[f"{key}_ret_dollar"] = None
                row[f"{key}_ret_pct"] = None
            else:
                row[f"{key}_ret_dollar"] = float(val) - float(prev_val)
                row[f"{key}_ret_pct"] = (float(val) / float(prev_val) - 1.0) if float(prev_val) != 0.0 else None
        self._alloc_rows.append(row)

    def next(self):
        if self.p.allocation_csv:
            dt = self._target_data.datetime.date(0)
            values = self._alloc_values_snapshot()
            if self._alloc_last_date is None:
                self._alloc_last_date = dt
                self._alloc_last_values = values
            else:
                if dt != self._alloc_last_date:
                    self._flush_alloc_day(self._alloc_last_date, self._alloc_last_values)
                    self._alloc_prev_day_values = self._alloc_last_values
                    self._alloc_last_date = dt
                self._alloc_last_values = values
        if self.p.debug and (len(self) % self.p.debug_every == 0):
            dt = self._target_data.datetime.datetime(0)
            row = {
                "date_utc": pd.to_datetime(dt, utc=True, errors="coerce"),
                "value": float(self.broker.getvalue()),
                "cash": float(self.broker.getcash()),
                "target": float(self.p.target),
            }
            row["close"] = float(self._target_data.close[0])
            row["pos"] = float(self.getposition(self._target_data).size)
            self._debug_rows.append(row)
        if self._ordered:
            return
        self.order_target_percent(data=self._target_data, target=self.p.target)
        self._ordered = True

    def stop(self):
        if self.p.debug and self.p.debug_csv and self._debug_rows:
            pd.DataFrame(self._debug_rows).to_csv(self.p.debug_csv, index=False)
        if self.p.allocation_csv and self._alloc_last_date is not None:
            self._flush_alloc_day(self._alloc_last_date, self._alloc_last_values)
            if self._alloc_rows:
                pd.DataFrame(self._alloc_rows).to_csv(self.p.allocation_csv, index=False)


class TrainML_Strategy(bt.Strategy):
    # Online ML loop: use precomputed tensors (inputs/targets) instead of live data lines.
    # _slice_inputs/_slice_target pull a single-step window; wrepo is truncated up to the
    # current primary timestamp via searchsorted to prevent future leakage.
    # After warmup, every train_every bars trains on the previous bar via GradientTape,
    # adding any model-regularization losses, then applies gradients with the optimizer.
    # Each bar also runs inference for the current index, maps outputs to data feeds
    # (alloc_index for single-asset, alloc_indices for multi-asset), clips to [0, 1],
    # optionally normalizes, and submits order_target_percent per data.
    params = dict(
        model=None,
        optimizer=None,
        loss_fn=None,
        inputs=None,
        targets=None,
        train_mode=True,
        train_full_sequence=False,
        train_epochs=1,
        train_progress=True,
        backtest_progress_every=100,
        fast_train_mode=False,
        enabled_assets=None,
        alloc_index=1,
        alloc_indices=None,
        cash_index=None,
        warmup=1,
        train_every=1,
        clip_alloc=True,
        normalize_alloc=True,
        track_daily_performance=True,
        rfr_series=None,
        rfr_day_count=360,
        accrue_rfr=True,
        allocation_csv=None,
        debug=False,
        debug_every=1,
        debug_csv=None,
    )

    def __init__(self):
        if self.p.model is None:
            raise ValueError("TrainML_Strategy requires a model instance")
        if self.p.inputs is None:
            raise ValueError("TrainML_Strategy requires inputs")
        if self.p.train_mode and self.p.targets is None and not self.p.train_full_sequence:
            raise ValueError("TrainML_Strategy requires targets in train_mode")
        self.model = self.p.model
        self.optimizer = self.p.optimizer or tf.keras.optimizers.Adam(1e-4)
        self.loss_fn = self.p.loss_fn or tf.keras.losses.MeanSquaredError()
        if getattr(self.model, "optimizer", None) is None:
            self.model.optimizer = self.optimizer
        if not getattr(self.model, "_is_compiled", False):
            try:
                self.model.compile(optimizer=self.optimizer, loss=self.loss_fn)
            except Exception:
                pass
        self.model.rfr_day_count = self.p.rfr_day_count

        (
            self.es_vals,
            self.gc_vals,
            self.sofr_vals,
            self.t10yie_vals,
            self.wrepo_vals,
            self.wrepo_ts,
            self.primary_ts,
        ) = self.p.inputs

        self.targets = None
        if self.p.targets is not None:
            self.targets = tf.convert_to_tensor(self.p.targets)
        self.primary_ts_np = self.primary_ts.numpy()
        if self.primary_ts_np.ndim > 1:
            self.primary_ts_np = self.primary_ts_np[0]
        self.wrepo_ts_np = self.wrepo_ts.numpy()
        self.daily_performance = []
        self._perf_last_date = None
        self._perf_last_value = None
        self._perf_prev_day_value = None
        if self.p.rfr_series:
            self.rfr_series = {k: float(v) / 100.0 for k, v in self.p.rfr_series.items()}
        else:
            self.rfr_series = {}
        self._rfr_dates = sorted(self.rfr_series.keys()) if self.rfr_series else []
        self._rfr_last_date = None
        self._rfr_cash_by_date = {}
        self._debug_rows = []
        self._total_bars = int(self.primary_ts_np.shape[0]) if self.primary_ts_np is not None else None
        self._enabled_assets = None
        if self.p.enabled_assets:
            self._enabled_assets = {str(x).strip() for x in self.p.enabled_assets}
        self._alloc_rows = []
        self._alloc_last_date = None
        self._alloc_last_values = {}
        self._alloc_prev_day_values = {}

    def _rfr_for_date(self, d):
        for i in range(len(self._rfr_dates) - 1, -1, -1):
            if self._rfr_dates[i] <= d:
                return self.rfr_series[self._rfr_dates[i]]
        return None

    def _slice_target(self, idx):
        if self.targets.shape.rank == 3:
            return self.targets[:, idx:idx + 1, :]
        if self.targets.shape.rank == 2:
            return self.targets[idx:idx + 1, :][:, None, :]
        return self.targets[idx:idx + 1][:, None, None]

    def _slice_inputs(self, idx):
        es = self.es_vals[:, idx:idx + 1, :]
        gc = self.gc_vals[:, idx:idx + 1, :]
        sofr = self.sofr_vals[:, idx:idx + 1, :]
        t10yie = self.t10yie_vals[:, idx:idx + 1, :]

        current_ts = int(self.primary_ts_np[idx])
        cut = int(np.searchsorted(self.wrepo_ts_np, current_ts, side="right"))
        wrepo_vals = self.wrepo_vals[:, :cut, :]
        wrepo_ts = self.wrepo_ts[:cut]

        if self.primary_ts.shape.rank == 1:
            primary_ts = self.primary_ts[idx:idx + 1]
        else:
            primary_ts = self.primary_ts[:, idx:idx + 1]

        return es, gc, sofr, t10yie, wrepo_vals, wrepo_ts, primary_ts

    def _alloc_values_snapshot(self):
        values = {}
        for i, data in enumerate(self.datas):
            name = data._name if data._name else f"data{i}"
            values[name] = _position_value(self, data)
        values["cash"] = float(self.broker.getcash())
        return values

    def _flush_alloc_day(self, day, values):
        row = {"date_utc": pd.to_datetime(day, utc=True, errors="coerce")}
        prev = self._alloc_prev_day_values or {}
        for key, val in values.items():
            row[f"{key}_value"] = float(val)
            prev_val = prev.get(key)
            if prev_val is None:
                row[f"{key}_ret_dollar"] = None
                row[f"{key}_ret_pct"] = None
            else:
                row[f"{key}_ret_dollar"] = float(val) - float(prev_val)
                row[f"{key}_ret_pct"] = (float(val) / float(prev_val) - 1.0) if float(prev_val) != 0.0 else None
        row["rfr_cash_added"] = float(self._rfr_cash_by_date.get(day, 0.0))
        self._alloc_rows.append(row)

    def next(self):
        idx = len(self) - 1
        if self.p.backtest_progress_every and (idx % int(self.p.backtest_progress_every) == 0):
            total = self._total_bars if self._total_bars is not None else "?"
            dt = self.data.datetime.datetime(0)
            print(f"[backtest] bar {idx + 1}/{total} date={dt}")
        if self.p.train_mode and self.p.train_full_sequence and self.p.fast_train_mode:
            return
        if self.p.accrue_rfr and self._rfr_dates:
            dt = self.data.datetime.date(0)
            if self._rfr_last_date is None:
                self._rfr_last_date = dt
            elif dt != self._rfr_last_date:
                delta_days = (dt - self._rfr_last_date).days
                if delta_days > 0:
                    rf = self._rfr_for_date(self._rfr_last_date)
                    if rf is not None:
                        cash = float(self.broker.getcash())
                        if cash != 0.0:
                            per_day = cash * (rf / float(self.p.rfr_day_count))
                            for offset in range(delta_days):
                                day = self._rfr_last_date + timedelta(days=offset)
                                self._rfr_cash_by_date[day] = self._rfr_cash_by_date.get(day, 0.0) + per_day
                            self.broker.add_cash(per_day * delta_days)
                self._rfr_last_date = dt
        if self.p.allocation_csv:
            dt = self.data.datetime.date(0)
            values = self._alloc_values_snapshot()
            if self._alloc_last_date is None:
                self._alloc_last_date = dt
                self._alloc_last_values = values
            else:
                if dt != self._alloc_last_date:
                    self._flush_alloc_day(self._alloc_last_date, self._alloc_last_values)
                    self._alloc_prev_day_values = self._alloc_last_values
                    self._alloc_last_date = dt
                self._alloc_last_values = values
        if self.p.track_daily_performance:
            dt = self.data.datetime.date(0)
            value = float(self.broker.getvalue())
            if self._perf_last_date is None:
                self._perf_last_date = dt
                self._perf_last_value = value
            else:
                if dt != self._perf_last_date:
                    if self._perf_prev_day_value is not None:
                        day_ret = (self._perf_last_value / self._perf_prev_day_value) - 1.0
                        self.daily_performance.append((self._perf_last_date, day_ret))
                    self._perf_prev_day_value = self._perf_last_value
                    self._perf_last_date = dt
                self._perf_last_value = value
        if idx < self.p.warmup:
            return

        if self.p.train_mode and not self.p.train_full_sequence and self.targets is not None and idx > 0 and (idx % self.p.train_every == 0):
            train_idx = idx - 1
            x_train = self._slice_inputs(train_idx)
            y_train = self._slice_target(train_idx)
            if hasattr(self.model, "_pending_loss_ts"):
                ts_unix = int(self.primary_ts_np[train_idx])
                self.model._pending_loss_ts = datetime.fromtimestamp(ts_unix, tz=timezone.utc)
            self.model.train_step((x_train, y_train))

        x_now = self._slice_inputs(idx)
        y_now = self.model(x_now, training=False)
        alloc_vec = y_now[0, 0]
        alloc_vec_len = alloc_vec.shape[0]
        if alloc_vec_len is None:
            alloc_vec_len = int(tf.shape(alloc_vec)[0])
        alloc_vec_len = int(alloc_vec_len)
        if self.p.alloc_indices is None:
            if len(self.datas) == 1:
                alloc_indices = {0: self.p.alloc_index}
            else:
                limit = min(len(self.datas), alloc_vec_len)
                alloc_indices = {i: i for i in range(limit)}
            cash_index = self.p.cash_index
            if cash_index is None and alloc_vec_len == len(self.datas) + 1:
                cash_index = alloc_vec_len - 1
        elif isinstance(self.p.alloc_indices, (list, tuple)):
            alloc_indices = {i: idx for i, idx in enumerate(self.p.alloc_indices)}
            cash_index = self.p.cash_index
            if cash_index is None and alloc_vec_len == len(self.datas) + 1 and len(alloc_indices) == len(self.datas):
                cash_index = alloc_vec_len - 1
        else:
            alloc_indices = dict(self.p.alloc_indices)
            cash_index = alloc_indices.pop("cash", alloc_indices.pop("rfr", self.p.cash_index))
            if cash_index is None and alloc_vec_len == len(self.datas) + 1 and len(alloc_indices) == len(self.datas):
                cash_index = alloc_vec_len - 1

        allocs = []
        cash_alloc = None
        for i, data in enumerate(self.datas):
            key = data._name if data._name else i
            if self._enabled_assets is not None:
                if key not in self._enabled_assets and str(i) not in self._enabled_assets:
                    continue
            idx = alloc_indices.get(key, alloc_indices.get(i))
            if idx is None:
                continue
            alloc = float(alloc_vec[int(idx)])
            if self.p.clip_alloc:
                alloc = max(0.0, min(1.0, alloc))
            allocs.append((data, alloc))

        if cash_index is not None:
            cash_idx = int(cash_index)
            if 0 <= cash_idx < int(alloc_vec.shape[0]):
                cash_alloc = float(alloc_vec[cash_idx])
                if self.p.clip_alloc:
                    cash_alloc = max(0.0, min(1.0, cash_alloc))

        if self.p.normalize_alloc and (len(allocs) > 1 or cash_alloc is not None):
            total = sum(a for _, a in allocs)
            if cash_alloc is not None:
                total += cash_alloc
            if total > 0:
                allocs = [(d, a / total) for d, a in allocs]
                if cash_alloc is not None:
                    cash_alloc = cash_alloc / total

        if self.p.debug and (len(self) % self.p.debug_every == 0):
            dt = self.data.datetime.datetime(0)
            row = {
                "date_utc": pd.to_datetime(dt, utc=True, errors="coerce"),
                "value": float(self.broker.getvalue()),
                "cash": float(self.broker.getcash()),
            }
            alloc_np = np.asarray(alloc_vec)
            for j in range(int(alloc_np.shape[0])):
                row[f"alloc_raw_{j}"] = float(alloc_np[j])
            if cash_alloc is not None:
                row["cash_target"] = float(cash_alloc)
            allocs_by_name = {}
            for i, data in enumerate(self.datas):
                name = data._name if data._name else f"data{i}"
                for d, a in allocs:
                    if d is data:
                        allocs_by_name[name] = a
                        break
            for i, data in enumerate(self.datas):
                name = data._name if data._name else f"data{i}"
                row[f"{name}_close"] = float(data.close[0])
                row[f"{name}_pos"] = float(self.getposition(data).size)
                if name in allocs_by_name:
                    row[f"{name}_target"] = float(allocs_by_name[name])
            self._debug_rows.append(row)

        for data, alloc in allocs:
            self.order_target_percent(data=data, target=alloc)

    def stop(self):
        _tqdm_write("[train_full_sequence] backtest complete, entering stop()")
        if self.p.train_mode and self.p.train_full_sequence:
            epochs = max(1, int(self.p.train_epochs))
            iterator = range(epochs)
            if self.p.train_progress:
                try:
                    from tqdm import tqdm
                    iterator = tqdm(
                        iterator,
                        desc="train_full_sequence",
                        unit="epoch",
                        ncols=80,
                        bar_format="{l_bar}{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
                    )
                except Exception:
                    iterator = range(epochs)
            start_time = datetime.now(timezone.utc)
            _tqdm_write("[train_full_sequence] starting full-sequence training")
            for epoch_idx in iterator:
                if hasattr(self.model, "_pending_loss_ts") and self.primary_ts_np.size:
                    ts_unix = int(self.primary_ts_np[-1])
                    self.model._pending_loss_ts = datetime.fromtimestamp(ts_unix, tz=timezone.utc)
                res = self.model.train_step(self.p.inputs)
                if isinstance(res, dict) and "loss" in res:
                    try:
                        loss_val = float(res["loss"])
                        if hasattr(iterator, "set_postfix_str"):
                            sharpe_part = ""
                            if "sharpe" in res:
                                sharpe_val = float(res["sharpe"])
                                sharpe_part = f" sharpe={sharpe_val:.6g}"
                            alloc_part = ""
                            if "alloc_std" in res:
                                alloc_std = float(res["alloc_std"])
                                alloc_part = f" alloc_std={alloc_std:.2e}"
                            iterator.set_postfix_str(f"loss={loss_val:.6g}{sharpe_part}{alloc_part}")
                        else:
                            _tqdm_write(f"[train_full_sequence] epoch {epoch_idx + 1}/{epochs} loss={loss_val:.6g}")
                    except Exception:
                        pass
            end_time = datetime.now(timezone.utc)
            if hasattr(self.model, "loss_history") and self.model.loss_history:
                losses = self.model.loss_history[-epochs:]
                try:
                    last_loss = float(losses[-1])
                    best_loss = float(min(losses))
                    avg_loss = float(sum(losses) / len(losses))
                    dur_s = (end_time - start_time).total_seconds()
                    _tqdm_write(
                        f"[train_full_sequence] epochs={epochs} "
                        f"last={last_loss:.6g} best={best_loss:.6g} avg={avg_loss:.6g} "
                        f"elapsed_s={dur_s:.2f}"
                    )
                except Exception:
                    pass
            if hasattr(self.model, "save_versioned"):
                try:
                    try:
                        _ = self.model(self.p.inputs, training=False)
                    except Exception:
                        pass
                    saved = self.model.save_versioned()
                    print(f"[model] saved: {saved}")
                except Exception as exc:
                    print(f"[model] save failed: {exc}")
        if self.p.allocation_csv and self._alloc_last_date is not None:
            self._flush_alloc_day(self._alloc_last_date, self._alloc_last_values)
            if self._alloc_rows:
                pd.DataFrame(self._alloc_rows).to_csv(self.p.allocation_csv, index=False)
        if not self.p.track_daily_performance:
            return
        if self._perf_last_date is None or self._perf_prev_day_value is None:
            return
        if self._perf_last_value is None:
            return
        day_ret = (self._perf_last_value / self._perf_prev_day_value) - 1.0
        self.daily_performance.append((self._perf_last_date, day_ret))
        if self.p.debug and self.p.debug_csv and self._debug_rows:
            pd.DataFrame(self._debug_rows).to_csv(self.p.debug_csv, index=False)


def _extract_analyzers(strategy):
    analyzer_data = {}
    analyzers = getattr(strategy, "analyzers", None)
    if analyzers is None:
        return analyzer_data
    for name in ("timereturn", "timereturn_daily", "returns", "sharpe", "drawdown", "trades"):
        if hasattr(analyzers, name):
            analyzer_data[name] = getattr(analyzers, name).get_analysis()
    return analyzer_data


def _summarize_metrics(
    strategy,
    cerebro,
    sharpe_rfr_series=None,
    sharpe_rfr_day_count=360,
    sharpe_annual_factor=252.0,
):
    analyzers = _extract_analyzers(strategy)
    summary = {
        "final_value": float(cerebro.broker.getvalue()),
        "final_cash": float(cerebro.broker.getcash()),
    }
    returns = analyzers.get("returns", {})
    sharpe = analyzers.get("sharpe", {})
    drawdown = analyzers.get("drawdown", {})

    summary["return_total"] = returns.get("rtot")
    summary["return_annual"] = returns.get("rnorm")
    summary["sharpe"] = sharpe.get("sharperatio")
    timereturn_daily = analyzers.get("timereturn_daily", {})
    if timereturn_daily:
        if sharpe_rfr_series is None and hasattr(strategy, "rfr_series"):
            sharpe_rfr_series = getattr(strategy, "rfr_series")
        sharpe_curve = _cumulative_sharpe_from_timereturn(
            timereturn_daily,
            annual_factor=sharpe_annual_factor,
            rfr_series=sharpe_rfr_series,
            rfr_day_count=sharpe_rfr_day_count,
        )
        if not sharpe_curve.empty:
            series = sharpe_curve["sharpe_cum"].dropna()
            if not series.empty:
                summary["sharpe_cum"] = float(series.iloc[-1])
    summary["max_drawdown"] = drawdown.get("max", {}).get("drawdown")

    return summary


def _equity_curve_from_timereturn(timereturn, start_value):
    if not timereturn:
        return pd.DataFrame(columns=["date_utc", "equity"])
    dates = sorted(timereturn.keys())
    equity = float(start_value)
    rows = []
    for dt in dates:
        equity *= 1.0 + float(timereturn[dt])
        rows.append((pd.to_datetime(dt, utc=True, errors="coerce"), equity))
    return pd.DataFrame(rows, columns=["date_utc", "equity"])


def _cumulative_sharpe_from_timereturn(
    timereturn,
    annual_factor=252.0,
    rfr_series=None,
    rfr_day_count=360,
):
    if not timereturn:
        return pd.DataFrame(columns=["date_utc", "sharpe_cum"])
    dates = sorted(timereturn.keys())
    returns = [float(timereturn[d]) for d in dates]
    rfr_series = rfr_series or {}
    if rfr_series:
        rfr_series = {k: (float(v) / 100.0 if float(v) > 1.0 else float(v)) for k, v in rfr_series.items()}
        rfr_dates = sorted(rfr_series.keys())
    else:
        rfr_dates = []

    def _rf_for_date(d):
        if hasattr(d, "date"):
            d = d.date()
        for i in range(len(rfr_dates) - 1, -1, -1):
            rd = rfr_dates[i]
            if hasattr(rd, "date"):
                rd = rd.date()
            if rd <= d:
                return rfr_series[rfr_dates[i]]
        return 0.0

    excess = []
    for d, r in zip(dates, returns):
        if r <= -1.0:
            excess.append(None)
            continue
        rf = _rf_for_date(d)
        rf_daily = float(rf) / float(rfr_day_count) if rf is not None else 0.0
        if rf_daily <= -1.0:
            excess.append(None)
            continue
        excess.append(float(np.log1p(r) - np.log1p(rf_daily)))
    sharpe_vals = []
    min_days = 7
    for i in range(len(excess)):
        window = [v for v in excess[: i + 1] if v is not None]
        if len(window) < min_days:
            sharpe_vals.append(0.0)
            continue
        arr = np.asarray(window, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1))
        if std < 1e-8:
            sharpe_vals.append(0.0)
        else:
            sharpe_vals.append((mean / std) * float(np.sqrt(annual_factor)))
    rows = [
        (pd.to_datetime(d, utc=True, errors="coerce"), s)
        for d, s in zip(dates, sharpe_vals)
    ]
    return pd.DataFrame(rows, columns=["date_utc", "sharpe_cum"])

def _is_intraday_timeframe(timeframe):
    return timeframe is not None and timeframe < bt.TimeFrame.Days


def compare_strategies_with_equity(
    strategies,
    data_builder,
    cerebro_builder=build_cerebro,
    cerebro_kwargs=None,
    data_kwargs=None,
    strategy_kwargs=None,
    plot_filename=None,
    plot_title="Equity Curve Comparison",
    equity_csv=None,
    intraday_csv=None,
    sharpe_csv=None,
    sharpe_plot_filename=None,
    sharpe_plot_title="Cumulative Sharpe",
    sharpe_rfr_series=None,
    sharpe_rfr_day_count=360,
    sharpe_annual_factor=252.0,
):
    cerebro_kwargs = cerebro_kwargs or {}
    data_kwargs = data_kwargs or {}
    strategy_kwargs = strategy_kwargs or {}
    rows = []
    equity_df = None
    intraday_df = None
    sharpe_df = None
    for entry in strategies:
        if isinstance(entry, tuple):
            name, strategy_cls = entry
        else:
            strategy_cls = entry
            name = strategy_cls.__name__
        cerebro = cerebro_builder(**cerebro_kwargs)
        start_value = float(cerebro.broker.getvalue())
        data_builder(cerebro, **data_kwargs)
        strategy, metrics = run_strategy(
            cerebro,
            strategy_cls,
            strategy_kwargs.get(name),
            sharpe_rfr_series=sharpe_rfr_series,
            sharpe_rfr_day_count=sharpe_rfr_day_count,
            sharpe_annual_factor=sharpe_annual_factor,
        )
        if metrics is None or strategy is None:
            continue
        metrics["strategy"] = name
        rows.append(metrics)
        timereturn_daily = strategy.analyzers.timereturn_daily.get_analysis() if hasattr(strategy.analyzers, "timereturn_daily") else {}
        curve = _equity_curve_from_timereturn(timereturn_daily, start_value)
        curve = curve.rename(columns={"equity": name})
        if equity_df is None:
            equity_df = curve
        else:
            equity_df = pd.merge(equity_df, curve, on="date_utc", how="outer")
        sharpe_curve = _cumulative_sharpe_from_timereturn(
            timereturn_daily,
            annual_factor=sharpe_annual_factor,
            rfr_series=sharpe_rfr_series,
            rfr_day_count=sharpe_rfr_day_count,
        )
        sharpe_curve = sharpe_curve.rename(columns={"sharpe_cum": name})
        if sharpe_df is None:
            sharpe_df = sharpe_curve
        else:
            sharpe_df = pd.merge(sharpe_df, sharpe_curve, on="date_utc", how="outer")

        if intraday_csv:
            timeframe = getattr(strategy.datas[0], "_timeframe", None) if strategy.datas else None
            if _is_intraday_timeframe(timeframe):
                timereturn = strategy.analyzers.timereturn.get_analysis() if hasattr(strategy.analyzers, "timereturn") else {}
                intraday_curve = _equity_curve_from_timereturn(timereturn, start_value)
                intraday_curve = intraday_curve.rename(columns={"equity": name})
                if intraday_df is None:
                    intraday_df = intraday_curve
                else:
                    intraday_df = pd.merge(intraday_df, intraday_curve, on="date_utc", how="outer")

    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    metrics_df = pd.DataFrame(rows).set_index("strategy")
    if equity_df is None or equity_df.empty:
        return metrics_df, pd.DataFrame()

    equity_df = equity_df.sort_values("date_utc")
    if equity_csv:
        equity_df.to_csv(equity_csv, index=False)
    if intraday_csv and intraday_df is not None and not intraday_df.empty:
        intraday_df = intraday_df.sort_values("date_utc")
        intraday_df.to_csv(intraday_csv, index=False)
    if plot_filename:
        series_specs = []
        for col in equity_df.columns:
            if col == "date_utc":
                continue
            series_specs.append({"col": col, "label": col})
        plot_multi_axis(equity_df, "date_utc", series_specs, plot_title, plot_filename)
    if sharpe_csv and sharpe_df is not None and not sharpe_df.empty:
        sharpe_df = sharpe_df.sort_values("date_utc")
        sharpe_df.to_csv(sharpe_csv, index=False)
    if sharpe_plot_filename and sharpe_df is not None and not sharpe_df.empty:
        series_specs = []
        for col in sharpe_df.columns:
            if col == "date_utc":
                continue
            series_specs.append({"col": col, "label": col})
        plot_multi_axis(sharpe_df, "date_utc", series_specs, sharpe_plot_title, sharpe_plot_filename)

    return metrics_df, equity_df


def run_strategy(
    cerebro,
    strategy_cls,
    strategy_kwargs=None,
    sharpe_rfr_series=None,
    sharpe_rfr_day_count=360,
    sharpe_annual_factor=252.0,
):
    strategy_kwargs = strategy_kwargs or {}
    cerebro.addstrategy(strategy_cls, **strategy_kwargs)
    results = cerebro.run()
    if not results:
        return None, None
    strategy = results[0]
    metrics = _summarize_metrics(
        strategy,
        cerebro,
        sharpe_rfr_series=sharpe_rfr_series,
        sharpe_rfr_day_count=sharpe_rfr_day_count,
        sharpe_annual_factor=sharpe_annual_factor,
    )
    return strategy, metrics


def compare_strategies(
    strategies,
    data_builder,
    cerebro_builder=build_cerebro,
    cerebro_kwargs=None,
    data_kwargs=None,
    strategy_kwargs=None,
):
    cerebro_kwargs = cerebro_kwargs or {}
    data_kwargs = data_kwargs or {}
    strategy_kwargs = strategy_kwargs or {}
    rows = []
    for entry in strategies:
        if isinstance(entry, tuple):
            name, strategy_cls = entry
        else:
            strategy_cls = entry
            name = strategy_cls.__name__
        cerebro = cerebro_builder(**cerebro_kwargs)
        data_builder(cerebro, **data_kwargs)
        _, metrics = run_strategy(cerebro, strategy_cls, strategy_kwargs.get(name))
        if metrics is None:
            continue
        metrics["strategy"] = name
        rows.append(metrics)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("strategy")

#endregion


''' TRAINING THE MODEL '''
#region ML Keras
run_main_kwargs = {
    "start_date":datetime(2025, 6, 22, tzinfo=timezone.utc),
    "end_date":datetime(2025, 12, 30, 23, 59, 59, tzinfo=timezone.utc),
    "ticker_specs":[
        {
            "symbol": "ES",
            "secType": "FUT",
            "exchange": "CME",
            "currency": "USD",
            "contract_month": "202603",
            "use_synthetic": False,
            "synthetic_use_ticks": True,
            "synthetic_progress_bar":True,
            "synthetic_bidask_what_to_show": "BID_ASK",
            "synthetic_trade_what_to_show": "TRADES",
            "use_rth": 1,
            "synthetic_rth_hours":("09:30", "16:00"),
            "synthetic_rth_tz": "US/Eastern"
        },
        {
            "symbol": "GC",
            "secType": "FUT",
            "exchange": "COMEX",
            "currency": "USD",
            "contract_month": "202603",
            "use_synthetic": False,
            "synthetic_use_ticks": True,
            "synthetic_progress_bar":True,
            "synthetic_bidask_what_to_show": "BID_ASK",
            "synthetic_trade_what_to_show": "TRADES",
            "use_rth": 1,
            "synthetic_rth_hours":("09:30", "16:00"),
            "synthetic_rth_tz": "US/Eastern"
        },
    ],
    "fred_specs":None,
    "bar_size":"30 mins",
    "duration_unit":"M",
    "include_pct":False,
    "client_id_start":3,
    "base_prefix":"es",
    "output_csv":False,
    "wrepo_l0_granularity":"daily",
    "normalized_units":1,
    "raw_units":1,
    "ticker_units":2,
    "dense_alloc_output":3,
    "data_multiple":2,
    "print_rows":30,
    "chart_kwargs":None,
    "targets":None,
    "model_dir":"models",
    "model_prefix":"trainml",
    "load_latest_model":True,
    "load_latest_weights_first":True,
}

bundle = run_main(**run_main_kwargs)

price_map = {
    "ES": {"price_col": "es_mid_hl", "override_ohlc": True},
    "GC": {"price_col": "gc_mid_hl", "override_ohlc": True},
}

bt_data_kwargs = {
    "df": bundle["dataframe"],
    "price_map": price_map,
}
bt_timeframe, bt_compression = _bar_size_to_bt_timeframe(run_main_kwargs.get("bar_size"))
if bt_timeframe is not None:
    bt_data_kwargs["timeframe"] = bt_timeframe
    bt_data_kwargs["compression"] = bt_compression

cerebro_kwargs = {
    "cash": 100000,
    "commission": 0.0,
    "slippage_perc": 0.0025,
    "sizer": None,
    "tradehistory": False,
}

strategy_kwargs = {
    "model": bundle["model"],
    "inputs": bundle["inputs"],
    "targets": bundle["targets"],
    "train_mode": True,
    "train_full_sequence": True,
    "fast_train_mode": True,
    "train_epochs": 500,
    "train_progress": True,
    "alloc_indices": {"ES": 1, "GC": 0},
    "cash_index": 2,
    "normalize_alloc": True,
    "rfr_series": bundle["rfr_series"],
    "allocation_csv": "allocations_trainml.csv",
    "enabled_assets": {"GC", "ES"},
}
if hasattr(strategy_kwargs["model"], "debug_gc_grad"):
    strategy_kwargs["model"].debug_gc_grad = True

pre_eval_kwargs = dict(strategy_kwargs)
pre_eval_kwargs.update(
    {
        "train_mode": False,
        "train_full_sequence": False,
        "fast_train_mode": False,
    }
)
comparison_pre, equity_pre = compare_strategies_with_equity(
    [("BuyHoldSP", BuyHoldSP_Strategy), ("TrainML", TrainML_Strategy)],
    data_builder=add_multi_pandas_data,
    cerebro_kwargs=cerebro_kwargs,
    data_kwargs=bt_data_kwargs,
    strategy_kwargs={
        "BuyHoldSP": {"target": 1.0, "target_data_name": "GC", "allocation_csv": "allocations_buyhold.csv"},
        "TrainML": pre_eval_kwargs,
    },
    plot_filename="equity_compare_pretrain.png",
    plot_title="Buy & Hold SP vs ML (Pre-Train)",
    equity_csv="equity_daily_pretrain.csv",
    intraday_csv="equity_intraday_pretrain.csv",
    sharpe_csv="sharpe_cumulative_pretrain.csv",
    sharpe_plot_filename="sharpe_cumulative_pretrain.png",
    sharpe_plot_title="Cumulative Sharpe (Pre-Train)",
    sharpe_rfr_series=bundle.get("rfr_series"),
    sharpe_rfr_day_count=360,
    sharpe_annual_factor=252.0,
)

comparison, equity = compare_strategies_with_equity(
    [("BuyHoldSP", BuyHoldSP_Strategy), ("TrainML", TrainML_Strategy)],
    data_builder=add_multi_pandas_data,
    cerebro_kwargs=cerebro_kwargs,
    data_kwargs=bt_data_kwargs,
    strategy_kwargs={
        "BuyHoldSP": {"target": 1.0, "target_data_name": "GC", "allocation_csv": "allocations_buyhold.csv"},
        "TrainML": strategy_kwargs,
    },
    plot_filename="equity_compare.png",
    plot_title="Buy & Hold SP vs ML (ES/GC/Cash)",
    equity_csv="equity_daily.csv",
    intraday_csv="equity_intraday.csv",
    sharpe_csv="sharpe_cumulative.csv",
    sharpe_plot_filename="sharpe_cumulative.png",
    sharpe_plot_title="Cumulative Sharpe (Daily)",
    sharpe_rfr_series=bundle.get("rfr_series"),
    sharpe_rfr_day_count=360,
    sharpe_annual_factor=252.0,
)

if strategy_kwargs.get("train_full_sequence"):
    eval_kwargs = dict(strategy_kwargs)
    eval_kwargs.update(
        {
            "train_mode": False,
            "train_full_sequence": False,
            "fast_train_mode": False,
        }
    )
    comparison_eval, equity_eval = compare_strategies_with_equity(
        [("BuyHoldSP", BuyHoldSP_Strategy), ("TrainML", TrainML_Strategy)],
        data_builder=add_multi_pandas_data,
        cerebro_kwargs=cerebro_kwargs,
        data_kwargs=bt_data_kwargs,
        strategy_kwargs={
            "BuyHoldSP": {"target": 1.0, "target_data_name": "GC", "allocation_csv": "allocations_buyhold.csv"},
            "TrainML": eval_kwargs,
        },
        plot_filename="equity_compare_posttrain.png",
        plot_title="Buy & Hold SP vs ML (Post-Train)",
        equity_csv="equity_daily_posttrain.csv",
        intraday_csv="equity_intraday_posttrain.csv",
        sharpe_csv="sharpe_cumulative_posttrain.csv",
        sharpe_plot_filename="sharpe_cumulative_posttrain.png",
        sharpe_plot_title="Cumulative Sharpe (Post-Train)",
        sharpe_rfr_series=bundle.get("rfr_series"),
        sharpe_rfr_day_count=360,
        sharpe_annual_factor=252.0,
    )

    try:
        pre = pd.read_csv("equity_daily_pretrain.csv")
        post = pd.read_csv("equity_daily_posttrain.csv")
        if "date_utc" in pre.columns and "date_utc" in post.columns:
            pre["date_utc"] = pd.to_datetime(pre["date_utc"], utc=True, errors="coerce")
            post["date_utc"] = pd.to_datetime(post["date_utc"], utc=True, errors="coerce")
            merged = pd.merge(
                pre[["date_utc", "TrainML"]].rename(columns={"TrainML": "TrainML_pre"}),
                post[["date_utc", "TrainML"]].rename(columns={"TrainML": "TrainML_post"}),
                on="date_utc",
                how="outer",
            )
            merged = merged.sort_values("date_utc")
            compare_plot = f"trainml_pre_post_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.png"
            plot_multi_axis(
                merged,
                "date_utc",
                [{"col": "TrainML_pre", "label": "TrainML (pre)"},
                 {"col": "TrainML_post", "label": "TrainML (post)"}],
                "TrainML Performance (Pre vs Post Training)",
                compare_plot,
            )
            both = pd.merge(
                pre.rename(columns={"BuyHoldSP": "BuyHoldSP", "TrainML": "TrainML_pre"}),
                post.rename(columns={"TrainML": "TrainML_post"}),
                on="date_utc",
                how="outer",
            ).sort_values("date_utc")
            combined_plot = f"pre_post_combined_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.png"
            plot_multi_axis(
                both,
                "date_utc",
                [
                    {"col": "BuyHoldSP", "label": "BuyHold"},
                    {"col": "TrainML_pre", "label": "TrainML (pre)"},
                    {"col": "TrainML_post", "label": "TrainML (post)"},
                ],
                "Pre vs Post Training (BuyHold + TrainML)",
                combined_plot,
            )
    except Exception:
        pass

    try:
        z = bundle["model"](
            (bundle["inputs"][0], bundle["inputs"][1], bundle["inputs"][2], bundle["inputs"][3], bundle["inputs"][4], bundle["inputs"][5], bundle["inputs"][6]),
            training=False,
        )
        z_np = z.numpy()
        z_df = pd.DataFrame(z_np.reshape(-1, 3), columns=["Gold Allocation", "S&P Allocation", "RFR Allocation"])
        report_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = f"allocation_report_{report_ts}.txt"
        stats_lines = []
        for col in z_df.columns:
            mean_val = float(z_df[col].mean())
            std_val = float(z_df[col].std(ddof=1))
            line = f"{col}: mean={mean_val:.6f} std={std_val:.6f}"
            _tqdm_write(line)
            stats_lines.append(line)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("Allocation Summary (Post-Train)\n")
            f.write(f"generated_utc={datetime.now(timezone.utc).isoformat()}\n")
            for line in stats_lines:
                f.write(line + "\n")
        hist_path = f"allocation_distribution_{report_ts}.png"
        plt.figure(figsize=(10, 6))
        bins = np.linspace(0.0, 1.0, 51)
        for col in z_df.columns:
            plt.hist(z_df[col].to_numpy(), bins=bins, alpha=0.5, label=col)
        plt.title("Allocation Distributions (Post-Train)")
        plt.xlabel("Allocation (0..1)")
        plt.ylabel("Count")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(hist_path, dpi=150)
        plt.close()
    except Exception:
        pass

if hasattr(bundle.get("model"), "loss_history") and bundle["model"].loss_history:
    history_path = "training_history.csv"
    epochs = list(range(1, len(bundle["model"].loss_history) + 1))
    sharpe_hist = getattr(bundle["model"], "sharpe_history", None)
    rows = []
    for i, loss_val in enumerate(bundle["model"].loss_history):
        row = {
            "epoch": epochs[i],
            "loss": float(loss_val),
        }
        if sharpe_hist and i < len(sharpe_hist):
            row["sharpe"] = float(sharpe_hist[i])
        rows.append(row)
    hist_df = pd.DataFrame(rows)
    if os.path.exists(history_path):
        try:
            prev = pd.read_csv(history_path)
            offset = int(prev["epoch"].max()) if "epoch" in prev.columns and not prev.empty else 0
            hist_df["epoch"] = hist_df["epoch"] + offset
            hist_df = pd.concat([prev, hist_df], ignore_index=True)
        except Exception:
            pass
    hist_df.to_csv(history_path, index=False)
    if "epoch" not in hist_df.columns:
        hist_df["epoch"] = np.arange(1, len(hist_df) + 1, dtype=int)

    if "loss" in hist_df.columns and not hist_df["loss"].isna().all():
        loss_plot = f"loss_epoch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.png"
        plot_multi_axis(
            hist_df,
            "epoch",
            [{"col": "loss", "label": "loss"}],
            "Training Loss (Epoch)",
            loss_plot,
            x_label="Epoch",
            use_date_xaxis=False,
        )
    if "sharpe" in hist_df.columns and not hist_df["sharpe"].isna().all():
        sharpe_plot = f"sharpe_epoch_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.png"
        plot_multi_axis(
            hist_df,
            "epoch",
            [{"col": "sharpe", "label": "sharpe"}],
            "Training Sharpe (Epoch)",
            sharpe_plot,
            x_label="Epoch",
            use_date_xaxis=False,
        )

"""
cerebro = build_cerebro(**cerebro_kwargs)
add_multi_pandas_data(cerebro, **bt_data_kwargs)
strategy, metrics = run_strategy(cerebro, TrainML_Strategy, strategy_kwargs)
"""

#endregion
