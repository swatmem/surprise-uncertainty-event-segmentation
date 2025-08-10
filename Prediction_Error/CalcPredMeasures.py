import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
import pickle
import os
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import entropy


def CrossEntropy(pv : np.ndarray, sort: bool = True) -> np.ndarray:
    """
    Calculates the cross entropy of an array of distributions.

    Args:
        pv (np.ndarray): An array of distributions.
        sort (bool): Whether the distributions are sorted. Default is True.

    Returns:
        np.ndarray: An array of cross entropy values.
    """
    out = Entropy(pv)[1:] + KLDivergence(pv,sort)
    return np.array(out)


def Entropy(pv : np.ndarray) -> np.ndarray:
    """
    Calculates the entropy of of an array of distributions.

    Args:
        pv (np.ndarray): An array of distributions.

    Returns:
        np.ndarray: An array of entropy values.
    """
    out = []
    for i in range(pv.shape[0]):
        out.append(entropy(pv[i,:]))
    return np.array(out)


def TransientSurprise(arr: np.ndarray, drift: float) -> np.ndarray:
    """
    Calculates the transient surprise of an array.

    Args:
        arr (np.ndarray): An array of values.
        drift (float): The drift value.

    Returns:
        np.ndarray: An array of transient surprise values.
    """
    mu = np.empty(arr.shape[0],dtype=float)
    output = np.empty(arr.shape[0],dtype=float)

    mu[0] = np.average(arr)
    output[0] = arr[0]/mu[0]
    
    for i in range(1,arr.shape[0]):
        mu[i]= mu[i-1] + (arr[i]-mu[i-1]) * drift
        output[i] = arr[i]/mu[i-1]
    return output


def Surprisal(arr: np.ndarray) -> np.ndarray:
    """
    Calculates the surprisal of an array.

    Args:
        arr (np.ndarray): An array of values.

    Returns:
        np.ndarray: An array of surprisal values.
    """
    output = -np.log(arr)
    return output


def KLDivergence(pv : np.ndarray, sort: bool = False) -> np.ndarray:
    """
    Calculates the Kullback-Leibler divergence of of an array of distributions.

    Args:
        pv (np.ndarray): An array of distributions.
        sort (bool): Whether the distributions are sorted. Default is True.

    Returns:
        np.ndarray: An array of Kullback-Leibler divergence values.
    """
    out = []
    for i in range(1,pv.shape[0]):
        if sort:
            out.append(entropy(np.sort(pv[i,:]),np.sort(pv[i-1,:])))
        else:
            out.append(entropy(pv[i,:],pv[i-1,:]))
    return np.array(out)


class PredMeasure():
    """
    Object that stores prediction error measures.

    Attributes:
        name (str): The name of the object.
        word (list): A list of words.
        BS (np.ndarray): An array of cross entropy values.
        Ent (np.ndarray): An array of entropy values.
        KLD (np.ndarray): An array of Kullback-Leibler divergence values.
    """
    def __init__(self, name : str, model_size: str, text : list, pv : np.ndarray, prob: np.ndarray, sort: bool = True) -> None:
        """
        Initializes the SurMeasure object. Calculate and store each prediction error measures.

        Args:
            name (str): The name of the object.
            model_size (str): The size of gpt2 used.
            text (list): A list of words.
            pv (np.ndarray): A probability vector.
            sort (bool): Whether the distributions are sorted. Default is True.
        """
        self.name = name
        self.model_size = model_size
        self.word = text
        self.words_prob = prob
        self.CE = CrossEntropy(pv,sort)
        self.Ent = Entropy(pv)
        self.KLD = KLDivergence(pv,sort)
        self.Sur = Surprisal(prob)

        self.sort = sort

    def save(self,path: str) -> None:
        """
        Saves the SurMeasure object to a file.

        Args:
            path (str): The path to the file.
        """
        with open(os.path.join(path,self.model_size,f'{self.name}_{"sorted" if self.sort else "unsorted"}.pickle'),'wb') as f:
            pickle.dump(self,f)
    
    def calc_transient_increase(self, shift: float):
        """ 
        Calculate the transient increase in prediction error measures.

        Args:
            shift (float): The amount of shift to apply to the prediction error measures.
        """
        self.Ent_tsi = TransientSurprise(self.Ent,shift)
        self.CE_tsi = TransientSurprise(self.CE,shift)
        self.KLD_tsi = TransientSurprise(self.KLD,shift)
        self.Sur_tsi = TransientSurprise(self.Sur,shift)
