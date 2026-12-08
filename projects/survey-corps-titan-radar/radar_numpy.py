import numpy as np

# Normal titan stats height is in range [3,13] mu= 8 std 2.5 speed [4,16] mu = 10, std 3
# Abnormal titan stats height[16,30] speed [15,30]


def create_titan_set(mu_h, std_h, mu_sp, std_sp, type):
    rng = np.random.default_rng()
    x_h = rng.normal(mu_h, std_h, size=(1000, 1))
    x_sp = rng.normal(mu_sp, std_sp, size=(1000, 1))
    merge_x = np.concatenate((x_h, x_sp), axis=1)
    if type == "normal":
        labels = np.zeros((1000, 1))
    else:
        labels = np.ones((1000, 1))
    return merge_x, labels

def permutate(x,y):
    p = np.random.permutation(len(x))
    return x[p],y[p]

def forward_pass(W,B,input,labels,neurons):
    x1 = input @ W #(batch_size,2)*(2,neurons) == (batch_size,neurons) shape van x2 (ypred)
    x2 = x1 + B
    loss = calc_MSE(labels,x2)
    return x2,loss

def backward_pass(W,B,loss,input,y_true,y_pred,lr=0.00002):
    dx1_dw = input # shape (batch_size,2)
    dx2_dx1 = 1
    dloss_dx2 = -(2/len(input))*(y_true-y_pred) # shape (batchsize,1)
    dx2_dB = 1 # X1 + B x1 is constant als we naar B afleiden dus word 1
    Gradient_W = dx1_dw.T @ dloss_dx2  # (batch_size,2) * (1) * (batch_size,1) == > (batch_size,2) * (batch_size,1) -> transposen zodat (2,batch_size)*(batch_size,1) -> Gradient_w =  (2,1)
    Gradient_B = dloss_dx2 * dx2_dB
    W_new = W - lr * Gradient_W

    print(W_new.shape)
    assert W_new.shape == W.shape
    B_new = B - lr * np.sum(Gradient_B)

    return W_new,B_new




def calc_MSE(y_true,y_pred):
    return np.mean((y_true - y_pred)**2)


def predict(W,B,input):
    x1 = input @ W
    x2 = x1 + B
    return x2

if __name__ == "__main__":
    mu_normal_h, std_normal_h = 8, 2.5
    mu_normal_sp, std_normal_sp = 10, 3
    x_normal, y_normal = create_titan_set(mu_normal_h, std_normal_h, mu_normal_sp, std_normal_sp, "normal")
    mu_abnormal_h, std_abnormal_h = 12, 3
    mu_abnormal_sp, std_abnormal_sp = 25, 5
    x_abnormal, y_abnormal = create_titan_set(mu_abnormal_h, std_abnormal_h, mu_abnormal_sp, std_abnormal_sp,
                                              "abnormal")
    x_full_set = np.concatenate((x_normal, x_abnormal), axis=0)
    y_full_set = np.concatenate((y_normal, y_abnormal), axis=0)
    x_full_set, y_full_set = permutate(x_full_set, y_full_set) #permuteren zodat de 0;n en 1'n labels door elkaar zijn als ik dan split voor train en validation set dat alles door elkaar is en niet enkel 0'n in train set zitten en 1tjes in validation set

    batch_size = 32
    neurons = 1
    W = np.random.randn(x_full_set.shape[1], neurons)
    B = np.random.randn(neurons)
    epochs = 5
    for j in range(epochs):
        for i in range(0,len(x_full_set),batch_size):
            x_batch = x_full_set[i:i+batch_size]
            y_batch = y_full_set[i:i+batch_size]
            y_pred,loss = forward_pass(W,B,x_batch,y_batch,neurons)
            W,B = backward_pass(W,B,loss,x_batch,y_batch,y_pred)
            print(f"epoch = {j} Weights = {W} biases = {B} loss = {loss} \n")


    y_test_pred = predict(W,B,x_full_set[300])
    print(f"predicted result: {y_test_pred} true result: {y_full_set[300]}")



