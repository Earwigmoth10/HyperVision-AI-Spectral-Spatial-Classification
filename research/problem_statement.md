# Problem statement

Given a hyperspectral cube and labels for a small fraction of its pixels, predict the class of
other pixels. Difficulties: many correlated bands but few labels; strong class imbalance
(Indian Pines: 20 to 2455 pixels per class); mixed pixels; and spatial correlation, which makes
randomly split test accuracy optimistic.

The question is not only "which model scores highest" but "does adding spatial information
help, and does the answer survive testing on spatially separate regions?"
