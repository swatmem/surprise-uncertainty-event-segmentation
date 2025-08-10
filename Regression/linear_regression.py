import numpy as np
import pandas as pd
import os, sys
import random
from sklearn.linear_model import Lasso,LinearRegression,Ridge # type: ignore
from sklearn.base import BaseEstimator # type: ignore

sys.path.append('.')

# Construct a n * W-n+1 feature matrix
def construct(xarr: np.ndarray, yarr: np.ndarray, n: int) -> tuple[np.ndarray,np.ndarray]:
    """
    Constructs a feature matrix from the given input arrays.

    Args:
        xarr (np.ndarray): The input array containing the independent variable(s).
        yarr (np.ndarray): The input array containing the dependent variable.
        n (int): The degree of the polynomial regression model.

    Returns:
        tuple[np.ndarray,np.ndarray]: A tuple containing the coefficients and the predicted values.

    Raises:
        ValueError: If the input array dimension is invalid.
    """
    if xarr.ndim == 1:
        return construct1d(xarr,yarr,n)
    elif xarr.ndim == 2:
        return construct2d(xarr,yarr,n)
    else:
        raise ValueError('Invalid array dimension')

def construct1d(xarr: np.ndarray, yarr: np.ndarray, n: int) -> tuple[np.ndarray,np.ndarray]:
    """
    Constructs a feature matrix from a 1D array by taking consecutive n-length segments.

    Args:
        xarr (numpy.ndarray): 1D array to be transformed into a feature matrix.
        yarr (numpy.ndarray): 1D array of target values.
        n (int): Length of consecutive segments to be taken from xarr.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: A tuple containing the feature matrix with shape (xarr.shape[0]-n+1, n) and the corresponding target values.
    """
    if xarr.shape[0] < yarr.shape[0]:
        xarr = xarr[-yarr.shape[0]:]
    output = np.empty((0,n))
    for i in range(xarr.shape[0]-n+1):
        output = np.concatenate((output,xarr[i:i+n][np.newaxis,:]),axis=0)
    yarr = yarr[-output.shape[0]:]

    return output, yarr

def construct_exp(xarr: np.ndarray, yarr: np.ndarray, n: int) -> tuple[np.ndarray,np.ndarray]:
    """
    Constructs a matrix and corresponding response vector for regression analysis. (Experimental feature)

    Args:
        xarr (np.ndarray): Array of predictor variables.
        yarr (np.ndarray): Array of response variable.
        n (int): Number of neighboring observations to include on each side of the current observation.

    Returns:
        tuple[np.ndarray,np.ndarray]: A tuple containing the experimental design matrix and corresponding response vector.
    """
    output = np.empty((0,2*n))
    for i in range(n,xarr.shape[0]-n):
        output = np.concatenate((output,xarr[i-n:i+n][np.newaxis,:]),axis=0)
    yarr = yarr[-output.shape[0]:]
    return output, yarr

def construct2d(xarr: np.ndarray, yarr: np.ndarray, n: int) -> tuple[np.ndarray,np.ndarray]:
    """
    Constructs a feature matrix from a 2D array by taking consecutive n-length segments.

    Args:
        xarr (numpy.ndarray): 2D array to be transformed into a feature matrix.
        yarr (numpy.ndarray): 1D array of target values.
        n (int): Length of consecutive segments to be taken from xarr.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: A tuple containing the feature matrix with shape (xarr.shape[0]-n+1, n) and the corresponding target values.
    """
    if xarr.shape[0] < yarr.shape[0]:
        xarr = xarr[:,-yarr.shape[0]:]
    output = np.empty((0,n, xarr.shape[1]))
    for i in range(xarr.shape[0]-n+1):
        output = np.concatenate((output, xarr[i:i+n, :][np.newaxis,:,:]),axis=0)
    yarr = yarr[-output.shape[0]:]
    
    return output, yarr

def reg_fit(x_train: np.ndarray, y_train: np.ndarray, alpha: float = 0.01, clf: BaseEstimator = None, type: str = 'Linear') -> BaseEstimator:
    """
    Fits a regression model on the given data.

    Args:
        x_train (np.ndarray): The training data.
        y_train (np.ndarray): The target values for the training data.
        alpha (float): The regularization strength of the model.
        model (BaseEstimator, optional): The regression model to fit. Defaults to None.
        type (str, optional): The type of regression model to fit. Defaults to 'Linear'.

    Returns:
        BaseEstimator: The fitted regression model.
    """
    if clf is None:
        match type:
            case 'Lasso':
                clf = Lasso(alpha=alpha,max_iter=100)
            case 'Ridge':
                clf = Ridge(alpha=alpha,max_iter=100)
            case 'Linear':
                clf = LinearRegression()
            case _:
                raise ValueError(f'Invalid regression type: {type}')
    
    clf = clf.fit(x_train,y_train)

    # print(f'Train score: {clf.score(x_train,y_train)}')
    # print(f'Test data score: {clf.score(x_test,y_test)}')
    
    return clf

if __name__ == '__main__':
    x = np.arange(2,12)
    y = np.arange(12)
    print(construct(x,y,3))