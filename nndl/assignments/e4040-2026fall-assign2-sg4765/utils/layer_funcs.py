#!/usr/bin/env/ python
# ECBM E4040 Fall 2025 Assignment 2
# This Python script contains various functions for layer construction.

import numpy as np


def affine_forward(x, w, b):
    """
    Computes the forward pass for an affine (fully-connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
        :param x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
        :param w: A numpy array of weights, of shape (D, M)
        :param b: A numpy array of biases, of shape (M,)

    :return:
        - out: output, of shape (N, M)
        - cache: x, w, b for back-propagation
    """
    num_train = x.shape[0]
    x_flatten = x.reshape((num_train, -1))
    out = np.dot(x_flatten, w) + b
    cache = (x, w, b)
    return out, cache

def affine_backward(dout, cache):
    """
    Computes the backward pass for an affine layer.

    Inputs:
        :param dout: Upstream derivative, of shape (N, M)
        :param cache: Tuple of:
                        x: Input data, of shape (N, d_1, ... d_k)
                        w: Weights, of shape (D, M)

    :return: a tuple of:
        - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
        - dw: Gradient with respect to w, of shape (D, M)
        - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache

    N = x.shape[0]
    x_flatten = x.reshape((N, -1))

    dx = np.reshape(np.dot(dout, w.T), x.shape)
    dw = np.dot(x_flatten.T, dout)
    db = np.dot(np.ones((N,)), dout)

    return dx, dw, db

def relu_forward(x):
    """
    Computes the forward pass for a layer of rectified linear units (ReLUs).

    Inputs:
        :param x: Inputs, of any shape
    
    :return: A tuple of:
        - out: Output, of the same shape as x
        - cache: x for back-propagation
    """
    out = np.zeros_like(x)
    out[np.where(x > 0)] = x[np.where(x > 0)]

    cache = x

    return out, cache

def relu_backward(dout, cache):
    """
    Computes the backward pass for a layer of rectified linear units (ReLUs).

    Inputs:
        :param dout: Upstream derivatives, of any shape
        :param cache: Input x, of same shape as dout

    :return: 
        dx - Gradient with respect to x
    """
    x = cache

    dx = np.zeros_like(x)
    dx[np.where(x > 0)] = dout[np.where(x > 0)]

    return dx

def softmax_loss(x, y):
    """
    Softmax loss function, vectorized version.
    y_prediction = argmax(softmax(x))

    Inputs:
        :param x: (float) a tensor of shape (N, #classes)
        :param y: (int) ground truth label, a array of length N

    :return: 
        loss - the loss function
        dx - the gradient wrt x
    """
    loss = 0.0
    num_train = x.shape[0]

    x = x - np.max(x, axis=1, keepdims=True)
    x_exp = np.exp(x)
    loss -= np.sum(x[range(num_train), y])
    loss += np.sum(np.log(np.sum(x_exp, axis=1)))

    loss /= num_train

    neg = np.zeros_like(x)
    neg[range(num_train), y] = -1

    pos = (x_exp.T / np.sum(x_exp, axis=1)).T

    dx = (neg + pos) / num_train

    return loss, dx

def conv2d_forward(x, w, b, pad, stride):
    """
    A Numpy implementation of 2-D image convolution.
    By 'convolution', simple element-wise multiplication and summation will suffice.
    The border mode is 'valid' - Your convolution only happens when your input and your filter fully overlap.
    Another thing to remember is that in TensorFlow, 'padding' means border mode (VALID or SAME). For this practice,
    'pad' means the number rows/columns of zeroes to concatenate before/after the edge of input.

    Inputs:
        :param x: Input data. Should have size (batch, height, width, channels).
        :param w: Filter. Should have size (filter_height, filter_width, channels, num_of_filters).
        :param b: Bias term. Should have size (num_of_filters, ).
        :param pad: Integer. The number of zeroes to pad along the height and width axis.
        :param stride: Integer. The number of pixels to move between 2 neighboring receptive fields.

    :return:
        A 4-D array. Should have size (batch, new_height, new_width, num_of_filters).

    Note:
    To calculate the output shape of your convolution, you need the following equations:
    new_height = ((height - filter_height + 2 * pad) // stride) + 1
    new_width = ((width - filter_width + 2 * pad) // stride) + 1
    For reference, visit this website:
    https://adeshpande3.github.io/A-Beginner%27s-Guide-To-Understanding-Convolutional-Neural-Networks-Part-2/
    """
    #######################################################################
    #                         TODO: YOUR CODE HERE                        #
    #######################################################################
    # raise NotImplementedError
    N, H, W, C = x.shape
    filter_height, filter_width, channels, num_filters = w.shape

    out_height = (H - filter_height + 2 * pad) // stride + 1
    out_width = (W - filter_width + 2 * pad) // stride + 1

    padded_x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant")

    out = np.zeros((N, out_height, out_width, num_filters), dtype=np.result_type(x, w, b))

    for n in range(N):
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * stride
                w_start = j * stride

                window = padded_x[n, h_start:h_start + filter_height, w_start:w_start + filter_width, :]

                for f in range(num_filters):
                    out[n, i, j, f] = (np.sum(window * w[:, :, :, f]) + b[f])

    return out
    #######################################################################
    #                           END OF YOUR CODE                          #
    #######################################################################
    

def conv2d_backward(d_top, x, w, b, pad, stride):
    """
    A lite Numpy implementation of 2-D image convolution back-propagation.

    Inputs:
        :param d_top: The derivatives of pre-activation values from the previous layer
                        with shape (batch, height_new, width_new, num_of_filters).
        :param x: Input data. Should have size (batch, height, width, channels).
        :param w: Filter. Should have size (filter_height, filter_width, channels, num_of_filters).
        :param b: Bias term. Should have size (num_of_filters, ).
        :param pad: Integer. The number of zeroes to pad along the height and width axis.
        :param stride: Integer. The number of pixels to move between 2 neighboring receptive fields.

    :return: 
        (d_w, d_b), i.e. the derivative with respect to w and b. For example, d_w means how a change of each value
            of weight w would affect the final loss function.

    Note:
    Normally we also need to compute d_x in order to pass the gradients down to lower layers, so this is merely a
    simplified version where we don't need to back-propagate.
    For reference, visit this website:
    http://www.jefkine.com/general/2016/09/05/backpropagation-in-convolutional-neural-networks/
    """
    filter_shape = w.shape
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)),
                    'constant', constant_values=0)
    d_w = np.zeros_like(w, dtype=np.float32)
    for filter_index in range(filter_shape[-1]):
        derivative = d_top[:, :, :, filter_index]
        for m in range(d_w.shape[0]):  # iterate filter height
            for n in range(d_w.shape[1]):  # iterate filter width
                s = 0
                for i in range(d_top.shape[1]):
                    for j in range(d_top.shape[2]):
                        for k in range(d_top.shape[0]):
                            s += derivative[k, i, j] * padded[k, i * stride + m, j * stride + n, :]
                d_w[m, n, :, filter_index] = s
    # Calculate derivative w.r.t. b
    d_b = np.sum(d_top, axis=(0, 1, 2))

    return d_w, d_b, d_w.shape
  
def avg_pool_forward(x, pool_size, stride):
    """
    A Numpy implementation of 2-D image average pooling.
    We take the average of all values in the window.

    Inputs:
    :params x: Input data. Should have size (batch, height, width, channels).
    :params pool_size: Integer. The size of a window in which you will perform average operations.
    :params stride: Integer. The number of pixels to move between 2 neighboring receptive fields.
    
    :return:
        A 4-D array. Should have size (batch, new_height, new_width, num_of_filters).

    Note:
    To calculate the output shape of your pooling, you need the following equations:
    new_height = ((height - pool_size) // stride) + 1
    new_width = ((width - pool_size) // stride) + 1
    """
    #######################################################################
    #                         TODO: YOUR CODE HERE                        #
    #######################################################################
    # raise NotImplementedError
    
    N, H, W, C = x.shape

    out_height = (H - pool_size) // stride + 1
    out_width = (W - pool_size) // stride + 1

    out = np.zeros((N, out_height, out_width, C), dtype=np.result_type(x.dtype, np.float32))

    for n in range(N):
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * stride
                w_start = j * stride

                window = x[n, h_start:h_start + pool_size, w_start:w_start + pool_size, :]
                out[n, i, j, :] = np.mean(window, axis=(0, 1))

    return out
    #######################################################################
    #                           END OF YOUR CODE                          #
    #######################################################################
    
    
def avg_pool_backward(dout, x, pool_size, stride):
    """
    THIS IS OPTIONAL AND WILL NOT BE CONSIDERED FOR GRADING
    
    A Numpy implementation of 2-D image average pooling back-propagation.
    
    During the forward pass, each output value was the average of all values in a window.
    Therefore, during backpropagation, we need to distribute the gradient equally to all
    elements that contributed to that average.
    
    For example, if pool_size=2, each element in the output was computed from 4 input elements.
    The gradient for each of those input elements would be dout * (1/4), as each element
    contributed equally to the mean.

    Inputs:
    :params dout: The derivatives of values from the previous layer
                 with shape (batch, height_new, width_new, num_of_filters).
    :params x: Input data. Should have size (batch, height, width, channels).
    :params pool_size: Integer. The size of a window in which you will perform average operations.
    :params stride: Integer. The number of pixels to move between 2 neighboring receptive fields.
    
    :return dx: 
        The derivative with respect to x, same shape as input x
    """
    #######################################################################
    #                         TODO: YOUR CODE HERE                        #
    #######################################################################
    # raise NotImplementedError
    dx = np.zeros(x.shape, dtype=np.result_type(x, dout, np.float32))

    N, out_height, out_width, C = dout.shape

    for n in range(N):
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * stride
                w_start = j * stride

                gradient = dout[n, i, j, :] / (pool_size ** 2)

                dx[n, h_start:h_start + pool_size, w_start:w_start + pool_size, :] += gradient

    return dx
    #######################################################################
    #                           END OF YOUR CODE                          #
    #######################################################################