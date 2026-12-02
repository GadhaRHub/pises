"""PiSES echo detector: the feature region detector of Echo_detector_ML_2.ipynb.

    core   : pre-processing and decoding (numpy / scipy only)
    model  : the network (EchoNetD) and loading its weights (needs PyTorch)
    widget : the Detector tab of the PiSES window (Qt)

To put in an improved detector, change ``model.py`` (network) and, if the
input or output changed, ``core.prepare_trace`` / ``core.decode``.
"""
