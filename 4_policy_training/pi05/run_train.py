import os, sys, yam_config
sys.path.insert(0,os.path.join(os.environ["OPENPI_DIR"],"scripts"))   # openpi checkout (with openpi_patches applied)
import train
from openpi.training import config as C
if __name__=="__main__": train.main(C.cli())
