from statistics import stdev

import tensorflow as tf
import numpy as np

if __name__ == "__main__":

    x_normal = tf.random_normal_initializer(mean=[8,10],stddev=[2.5,3])(shape=(1000,2))
    x_abnormal = tf.random_normal_initializer(mean=[12,25],stddev=[3,5])(shape=(1000,2))
    x = tf.concat([x_normal,x_abnormal],axis=0)
    y_normal = tf.zeros(shape=(1000,1))
    y_abnormal = tf.ones(shape=(1000,1))
    y = tf.concat([y_normal,y_abnormal],axis=0)
    W = tf.Variable(initial_value=np.zeros(shape=(2,1)))
    B = tf.Variable(initial_value=np.zeros(shape=(1,)))
    learning_rate = 0.001
    print(x.shape)
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(x,W)
        #y_pred = tf.add(y_pred,B)
        #loss = tf.reduce_mean(tf.square(y-y_pred))

    #gradient_W = tape.gradient(loss,W)
    #gradient_B = tape.gradient(loss,B)

    #W.assign_sub(learning_rate*gradient_W)
    #B.assign_sub(learning_rate*gradient_B)



