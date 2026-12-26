import sys, delta_patch  # noqa: F401  (patches ACTPolicy before training starts)
from lerobot.scripts.lerobot_train import main
sys.exit(main())
