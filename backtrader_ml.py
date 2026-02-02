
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
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from ibapi.contract import Contract
import tensorflow as tf
from tensorflow import keras
import ibapi
from fredapi import Fred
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

DISABLE_GPU = True
if DISABLE_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
    def __init__(self, normalized_units, raw_units, ticker_units, dense_alloc_output, wrepo_l0_granularity="base", **kwargs):
        super().__init__(**kwargs)

        self.normalized_units = normalized_units
        self.raw_units = raw_units
        self.dense_alloc_output = dense_alloc_output
        self.ticker_units = ticker_units
        self.wrepo_l0_granularity = wrepo_l0_granularity

        # this will take in raw_units+normalized_units PER TICKER. 
        self.dense_input_01 = keras.layers.Dense(
            units=(self.normalized_units+self.raw_units)*self.ticker_units, 
            activation=activations.leaky_relu, 
            kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0, seed=42)
        )

        self.dense_input_02 = keras.layers.Dense(
            units=self.dense_input_out,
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

if __name__ == "__main__":
    start_date = datetime(2025, 12, 1, tzinfo=timezone.utc)
    end_date = datetime(2025, 12, 30, 23, 59, 59, tzinfo=timezone.utc)

    #region test code
    '''
    merged = build_ticker_chart(
        start_date=start_date,
        end_date=end_date,
        ticker_specs=[
            {"symbol": "ES", "exchange": "CME", "contract_month": "202603", "label": "ES", "color": "tab:blue", "pct_color": "tab:green"},
            {"symbol": "GC", "exchange": "COMEX", "contract_month": "202603", "label": "GC", "color": "tab:purple", "pct_color": "tab:brown"},
        ],
        fred_specs=[
            {"series_id": "WREPO", "apply_l0": False, "out_col": "wrepo_l0", "label": "WREPO L0Increment", "color": "tab:orange"},
        ],
        bar_size="1 day",
        duration_unit="D",
        filename="es_wrepo.png",
        title="ES (Mar 2026) vs WREPO L0Increment (Dec 1 2025 - Jan 28 2026)",
        include_pct=True,
        client_id_start=1,
        l0_layer_cls=L0Increment_Preprocess_Layer,
        base_prefix="es",
    )

    merged.to_csv("es_wrepo_merged.csv", index=False)
    '''
    # endregion

    # quick model test using helper outputs
    merged_for_model = build_ticker_data(
        start_date=start_date,
        end_date=end_date,
        ticker_specs=[
            {"symbol": "ES", "exchange": "CME", "contract_month": "202603", "tz": "US/Eastern", "debug": True},
            {"symbol": "GC", "exchange": "COMEX", "contract_month": "202603", "tz": "US/Eastern", "debug": True},
        ],
        fred_specs=[
            {
                "series_id": "WREPO",
                "apply_l0": False,
                "value_col": "wrepo",
                "merge": "asof",
                "direction": "backward",
                "fill_method": None,
                "include_prior": True,
                "backfill_days": 400,
            },
            {
                "series_id": "SOFR",
                "apply_l0": False,
                "value_col": "sofr",
                "merge": "asof",
                "direction": "backward",
                "fill_method": None,
                "include_prior": True,
                "backfill_days": 400,
            },
            {
                "series_id": "T10YIE",
                "apply_l0": False,
                "value_col": "t10yie",
                "merge": "asof",
                "direction": "backward",
                "fill_method": None,
                "include_prior": True,
                "backfill_days": 400,
            },
        ],
        bar_size="1 day",
        duration_unit="D",
        include_pct=False,
        client_id_start=3,
        base_prefix="es",
    )

    merged_for_model.to_csv("es_wrepo_merged.csv", index=False)

    es_vals = tf.convert_to_tensor(merged_for_model["es_mid_hl"].to_numpy().reshape(1, -1, 1), tf.float32)
    gc_vals = tf.convert_to_tensor(merged_for_model["gc_mid_hl"].to_numpy().reshape(1, -1, 1), tf.float32)
    sofr_series = pd.to_numeric(merged_for_model["sofr"], errors="coerce").ffill().fillna(0.0)
    t10yie_series = pd.to_numeric(merged_for_model["t10yie"], errors="coerce").ffill().fillna(0.0)
    sofr_vals = tf.convert_to_tensor(sofr_series.to_numpy().reshape(1, -1, 1), tf.float32)
    t10yie_vals = tf.convert_to_tensor(t10yie_series.to_numpy().reshape(1, -1, 1), tf.float32)
    
    wrepo_series = pd.to_numeric(merged_for_model["wrepo"], errors="coerce")
    wrepo_series = wrepo_series.mask(wrepo_series == 0).ffill()
    wrepo_delta = wrepo_series.diff()
    first_idx = wrepo_series.first_valid_index()
    if first_idx is not None:
        wrepo_delta.loc[first_idx] = wrepo_series.loc[first_idx]
    wrepo_mask = wrepo_delta.notna() & (wrepo_delta != 0)
    if first_idx is not None:
        wrepo_mask.loc[first_idx] = True
    wrepo_updates = pd.DataFrame(
        {
            "date_utc": merged_for_model.loc[wrepo_mask, "date_utc"],
            "wrepo": wrepo_series.loc[wrepo_mask],
        }
    )
    wrepo_vals = tf.convert_to_tensor(wrepo_updates["wrepo"].to_numpy().reshape(1, -1, 1), tf.float32)
    wrepo_ts = tf.convert_to_tensor(wrepo_updates["date_utc"].astype("int64").to_numpy() // 10**9, tf.int64)
    if "date_unix" in merged_for_model.columns:
        primary_ts = tf.convert_to_tensor(pd.to_numeric(merged_for_model["date_unix"], errors="coerce").to_numpy(), tf.int64)
    else:
        primary_ts = tf.convert_to_tensor(merged_for_model["date_utc"].astype("int64").to_numpy() // 10**9, tf.int64)

    model = TestModel(normalized_units=1, raw_units=1, ticker_units=2, alloc_output=3, wrepo_l0_granularity="daily")
    z = model((es_vals, gc_vals, sofr_vals, t10yie_vals, wrepo_vals, wrepo_ts, primary_ts))

    z_np = z.numpy()
    os.system("clear")
    print(f"model output: shape={z_np.shape} dtype={z_np.dtype}")
    print(np.array2string(z_np, precision=4, suppress_small=True, threshold=20))

    #print(merged_for_model.head())
# endregion end testing

#endregion



''' SETUP BACKTRADER '''
#region backtrader setup

#endregion



''' TRAINING THE MODEL '''
#region ML Keras

#endregion
