import torch

# Detects gpu on windows or mac for best ML device configuration
def env_dev():
    """
    Returns the device type to be used for computation based on availability of CUDA and MPS.

    Returns:
        str: 'cuda' if CUDA is available, 'mps' if MPS is available, 'cpu' otherwise.
    """
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


if __name__ == '__main__':
    print(env_dev())