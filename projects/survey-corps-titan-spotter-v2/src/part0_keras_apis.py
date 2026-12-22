"""Part 0 (NEW): Chollet Ch. 7 — Keras Functional API, Subclassing, custom train_step & Metric.

All functions raise NotImplementedError until you implement them.
"""

from __future__ import annotations
import keras
from keras import layers
import tensorflow as tf
from keras import ops
def build_multihead_functional(input_shape=(64, 64, 3), n_classes=3):
    """Build a multi-head Keras Functional API model.

    Shared conv trunk:
      Input -> Conv2D(16, 3, padding="same", activation="relu")
            -> MaxPooling2D()
            -> Conv2D(32, 3, padding="same", activation="relu")
            -> GlobalAveragePooling2D()

    Two output heads returned as a dict:
      - "class_logits": Dense(n_classes, activation="softmax", name="class_logits")
      - "size_pred": Dense(2, activation="sigmoid", name="size_pred")  # relative (w, h)
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(16,3,padding="same",activation="relu")(inputs) # output hier na is 64,64,16 (padding same -> Images keeps width and height independent from kernel
    x = layers.MaxPooling2D()(x) # no pool_size so maxpooling does not downsize as poolsize default = (2,2) dus beiden worden gedeeld door 2
    x = layers.Conv2D(32,3,padding="same",activation="relu")(x) #output shape after this 32,32,32
    x = layers.GlobalAveragePooling2D()(x) # shape hierna is batchsize,channels -> (batchsize,32) de spatial dimensies verdwijen want default is False voor keepdims

    class_logits = layers.Dense(n_classes,activation="softmax",name="class_logits")(x)
    size_pred = layers.Dense(2,activation="sigmoid",name="size_pred")(x)

    output_heads = {
        "class_logits": class_logits,
        "size_pred": size_pred
    }
    model = keras.Model(inputs=inputs,outputs=output_heads)
    return model
    #raise NotImplementedError("Implement build_multihead_functional using keras.Input & Functional API.")


class SubclassTrunk(keras.Model):
    def __init__(self,n_classes,dropout_rate):
        super().__init__()
        self.global_pool = layers.GlobalAveragePooling2D()
        self.dropout = layers.Dropout(dropout_rate)
        self.forward = layers.Dense(n_classes,activation="softmax")
    def call(self,inputs,training=False):
        x = self.global_pool(inputs)
        x = self.dropout(x,training=training)
        output = self.forward(x)
        return output

class CustomStep(keras.Model):
    def __init__(self,base_model):
        super().__init__()
        self.model = base_model

    def train_step(self,data):
        input,target = data
        with tf.GradientTape() as tape:
            prediction = self.model(input,training=True)
            loss = self.compute_loss(y=target,y_pred=prediction)
        gradients = tape.gradient(loss,self.model.trainable_variables)
        self.optimizer.apply(gradients,self.model.trainable_variables)

        for metric in self.metrics:
            if metric.name =="loss":
                metric.update_state(loss)
            else:
                metric.update_state(target,prediction)

        return self.get_metrics_result()

def make_subclass_trunk(n_classes=3, dropout_rate=0.25):
    """Return an instance of a custom keras.Model subclass.

    Define layers in __init__ and wire them in call(self, inputs, training=False),
    making sure `training=training` is forwarded to Dropout.
    Output shape: (B, n_classes) with softmax activation.
    """
    model = SubclassTrunk(n_classes=n_classes,dropout_rate=dropout_rate)
    return model
    #raise NotImplementedError("Implement make_subclass_trunk with a keras.Model subclass.")


def make_custom_step_model(base_model):
    """Wrap `base_model` in a keras.Model subclass that overrides `train_step(self, data)`.

    Inside `train_step`:
      - Unpack `x, y = data`
      - Run forward pass inside `tf.GradientTape`
      - Compute loss via `self.compiled_loss(y, y_pred)`
      - Apply gradients via `self.optimizer.apply_gradients(zip(grads, self.trainable_variables))`
      - Update metrics via `self.compiled_metrics.update_state(y, y_pred)`
      - Return `{m.name: m.result() for m in self.metrics}`
    """
    custom_model = CustomStep(base_model=base_model)
    return custom_model
    #raise NotImplementedError("Implement make_custom_step_model overriding train_step.")


class CustomMetric(keras.metrics.Metric):
    def __init__(self, name="running_mean"):
        super().__init__(name=name)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, values, sample_weight=None):
        values = ops.cast(values, self.total.dtype)
        self.total.assign_add(ops.sum(values))
        self.count.assign_add(ops.size(values))

    def result(self):
        return ops.divide_no_nan(self.total, self.count)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)


def make_running_mean_metric(name="running_mean"):
    return CustomMetric(name=name)

def make_running_mean_metric(name="running_mean"):
    """Return a custom keras.metrics.Metric subclass tracking the running mean of scalar values.

    Must implement: __init__, update_state(self, values, sample_weight=None),
    result(self), and reset_state(self).
    """
    metric = CustomMetric(name=name)
    return metric
    #raise NotImplementedError("Implement make_running_mean_metric subclassing keras.metrics.Metric.")
