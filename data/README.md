# Data

Place the ISBI 2015 Cephalometric Landmark Detection Challenge data here:

```
data/
  images/            all 400 cephalograms (e.g. 001.bmp ... 400.bmp)
  train.csv   150 training images
  test1.csv   150 Test1 images
  test2.csv   100 Test2 images
```

## CSV format

Each CSV has a header and one row per image:

```
image,x1,y1,x2,y2,...,x19,y19
001.bmp,1234,567,...
```

- `image` is the filename inside `data/images/`.
- `x_i, y_i` are the 19 landmark coordinates in **original-image pixels**
  (the code converts to network-input space internally, and back to mm for
  metrics using a pixel spacing of 0.1 mm/px — the ISBI 2015 standard).

## Where the data comes from

The ISBI 2015 dataset is distributed via the Grand Challenge / the benchmark
paper (Wang et al., *A benchmark for comparison of dental radiography analysis
algorithms*, Medical Image Analysis, 2016). We do not redistribute it here.

## Using a different location

You can keep the data elsewhere and point to it with environment variables
(see `common/config.py`):

```bash
export CEPHALD_DATA_DIR=/path/to/isbi2015
export CEPHALD_IMG_DIR=/path/to/isbi2015/images    # optional, overrides images dir
```
