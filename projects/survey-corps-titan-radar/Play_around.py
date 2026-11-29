import numpy as np
import tensorflow as tf


if __name__=="__main__":
    x = 2
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = x*x
    print(y)
    print(f"\n {x}")
    gradient = tape.gradient(y, x)
    print(gradient)