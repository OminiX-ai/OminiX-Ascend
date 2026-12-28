# Media kernel registration

The measurement starts after device and stream setup. Eight synchronized
workers register the shared AIV image plus Qwen Image and MiniMax H3
private images and the H3 decoder. The two orders alternate which model
goes first. Each CSV row represents a new process. The time ends when all
eight workers finish registering. It excludes loading model weights,
verification and running a media request.

The prior release serialized registration across devices. The new loaders
publish a complete image per device and allow independent devices to load
in parallel. In 16 910B2 process runs the median fell from 6.372 to 3.502 ms.
After timing, each process ran two Euler kernels and a decoder mask check
on every device. Each handle belonged to the expected device. New runs
also verified that a negative ID resolves to the active device.

The CPU test is tests/test_media_loaders.sh. For the shared C cache use
the test target from ominix-aiv-kernels at 0be6943 or later.
