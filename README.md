# Image Processing from Scratch

Classical image processing algorithms written by hand in Python: histograms and image statistics, point operations, noise generation, spatial filtering, Sobel edge detection and Otsu thresholding. Each algorithm is applied to five standard test images, and the results are measured with MSE/PSNR and edge-pixel counts.

This was a lab assignment for the AI/ML lab course (UAI302P) at Thapar Institute of Engineering & Technology (TIET), Patiala. The rule was to build the core algorithms by hand, without OpenCV, scikit-learn or NumPy shortcuts such as `np.histogram`, `np.median` or `np.convolve`. NumPy is used only to store arrays and for basic element-wise arithmetic. Pillow is used only to read the TIFF files, and Matplotlib only to draw the plots.

## What's implemented

The notebook has five parts: A (exploration), B (point operations), C (noise and spatial filtering), D (edges and thresholding) and E (written answers to six questions about the results).

### Image statistics

- `min_max`: finds the smallest and largest pixel values with a single loop over the flattened pixels.
- `rgb_to_gray`: converts RGB to grayscale with the weights 0.299 R + 0.587 G + 0.114 B, rounding to the nearest integer.
- `histogram`: counts how often each pixel value from 0 to 255 occurs, using a list of 256 counters.
- `mean` and `variance`: plain running sums over every pixel.
- `cumulative_histogram`: running total of the histogram counts.
- `value_at_position`: returns the first pixel value whose cumulative count reaches position *k*.
- `median`: the middle pixel value, read from the cumulative histogram (it averages the two middle positions).
- `percentile`: the *p*-th percentile, read from the cumulative histogram in the same way.

### Point operations

- `negative`: `255 - r` for every pixel.
- `gamma_correction`: `s = 255 · (r / 255)^γ`, rounded to `uint8`.
- `contrast_stretch`: linearly maps the 2nd-to-98th percentile range onto 0–255 and clips values outside it.
- `histogram_equalisation`: builds a 256-entry lookup table from the normalised CDF and applies it to every pixel.

### Noise and spatial filtering

- `pad_image`: zero padding or edge-replicate padding by *p* pixels on every side.
- `conv2d`: applies a k×k kernel by adding k² shifted, weighted copies of the padded image, so there is no per-pixel loop. The kernel is not flipped, so strictly this is correlation; for the symmetric smoothing kernels the result is the same.
- `to_uint8`: clips to 0–255 and rounds.
- `salt_and_pepper`: sets each pixel to 0 or 255 with probability `density / 2` each, using Python's `random` module with a fixed seed.
- `box_muller`: turns two uniform random numbers into one standard-normal sample.
- `gaussian_noise`: adds `σ · N(0, 1)` noise from `box_muller` to every pixel.
- `gaussian_kernel`: builds a size×size Gaussian kernel from the 2-D Gaussian formula and divides by its sum so the weights add up to 1.
- `mean_filter` and `gaussian_filter`: `conv2d` with a box kernel or a Gaussian kernel and replicate padding.
- `median_filter`: stacks the k² shifted windows and runs a bubble sort across them with element-wise `np.minimum` and `np.maximum` (compare-and-swap at every pixel at once), then takes the middle layer.
- `apply_filter`: picks one of the five filters used in the experiments (Mean 3×3, Mean 5×5, Gaussian 5×5 with σ = 1.0, Median 3×3, Median 5×5) by name.

### Quality metrics

- `mse`: mean of the squared pixel differences, summed in a loop.
- `psnr`: `10 · log10(255² / MSE)` in dB.

### Edges and thresholding

- `sobel`: runs the 3×3 Sobel kernels through `conv2d` to get Gx and Gy, then computes the gradient magnitude `√(Gx² + Gy²)` and the direction in degrees (with element-wise `np.arctan2`).
- `otsu_threshold`: tries every threshold from 0 to 255 and keeps the one with the largest between-class variance, using running class weights and sums taken from the histogram.

The notebook also checks the pieces on small inputs: `pad_image` and `conv2d` on a 3×3 matrix, `median_filter` on a single bright pixel, and 100,000 `box_muller` samples.

## Results

All numbers below are copied from the notebook's saved outputs.

### Image properties and statistics (Part A)

| Image    | Height | Width | Channels | Min | Max |
|----------|-------:|------:|---------:|----:|----:|
| Peppers  | 512    | 512   | 3        | 0   | 237 |
| Mandrill | 512    | 512   | 3        | 0   | 255 |
| Moon     | 256    | 256   | 1        | 0   | 249 |
| Boat     | 512    | 512   | 1        | 0   | 255 |
| Gray21   | 512    | 512   | 1        | 0   | 255 |

Statistics of the grayscale versions:

| Image    | Mean   | Variance | Median |
|----------|-------:|---------:|-------:|
| Peppers  | 120.22 | 2902.73  | 121.0  |
| Mandrill | 129.62 | 1790.37  | 130.0  |
| Moon     | 127.76 | 769.28   | 131.0  |
| Boat     | 129.71 | 2178.76  | 143.0  |
| Gray21   | 127.04 | 5916.87  | 128.0  |

![Grayscale histograms of the five test images](images/histograms.png)
*Grayscale histograms of the five images. Moon has one narrow peak, Boat has a dark group and a bright peak, and Gray21 has 21 equal spikes.*

### Point operations (Part B)

- Moon's 2nd and 98th percentiles are 54 and 173, which are the bounds used for contrast stretching.
- Gray21 has 21 gray levels: 0, 12, 25, 38, 51, 64, 77, 90, 103, 116, 128, 140, 152, 164, 177, 190, 203, 216, 229, 242, 255. Its 2nd and 98th percentiles are 0 and 255.

Each operation applied to four of Gray21's levels:

| r   | Negative | Gamma 0.4 | Gamma 2.5 | Stretched | Equalised |
|----:|---------:|----------:|----------:|----------:|----------:|
| 0   | 255      | 0         | 0         | 0         | 0         |
| 64  | 191      | 147       | 8         | 64        | 64        |
| 128 | 127      | 194       | 46        | 128       | 128       |
| 255 | 0        | 255       | 255       | 255       | 255       |

![Moon image and histogram before and after histogram equalisation](images/moon_equalisation.png)
*Histogram equalisation on Moon, the lowest-contrast image: its narrow histogram is spread across the full 0–255 range.*

### Denoising (Part C)

The Box-Muller check on 100,000 samples gave a mean of 0.0006 and a standard deviation of 1.0024.

PSNR (dB) of each noisy and filtered Boat image against the clean original:

| Noise             | Noisy | Mean 3×3 | Mean 5×5 | Gaussian 5×5 | Median 3×3 | Median 5×5 |
|-------------------|------:|---------:|---------:|-------------:|-----------:|-----------:|
| Salt & pepper 5%  | 18.50 | 25.50    | 25.03    | 26.18        | **30.52**  | 27.13      |
| Salt & pepper 15% | 13.74 | 21.76    | 23.00    | 22.58        | **28.78**  | 26.77      |
| Gaussian σ = 10   | 28.13 | 28.98    | 26.09    | 29.20        | **29.46**  | 26.91      |
| Gaussian σ = 25   | 20.27 | 26.68    | 25.54    | **27.29**    | 25.82      | 25.66      |

The best value in each row is in bold.

![Boat with 15% salt-and-pepper noise and Gaussian noise (σ = 25), after each of the five filters](images/denoising_filters.png)
*Top row: 15% salt-and-pepper noise and the five filters. Bottom row: Gaussian noise with σ = 25 and the same filters.*

### Edges and thresholding (Part D)

![Sobel Gx, Gy, gradient magnitude and direction on the Boat image](images/sobel_boat.png)
*Sobel output on Boat: horizontal gradient, vertical gradient, magnitude and direction.*

Fine detail in Mandrill and Peppers, measured on the Sobel magnitude:

| Image    | Mean gradient magnitude | % pixels with magnitude > 100 |
|----------|------------------------:|------------------------------:|
| Peppers  | 47.34                   | 10.65                         |
| Mandrill | 117.22                  | 43.69                         |

Otsu thresholds: Moon 121, Boat 102, Gray21 116.

![Otsu thresholds on the Moon, Boat and Gray21 histograms, with the resulting binary images](images/otsu_thresholds.png)
*Otsu's threshold (red line) on each histogram, with the binary image below it. Only Boat, which has two clear peaks, gives a clean separation.*

Sobel edges (magnitude > 100) on Boat with 15% salt-and-pepper noise:

| Input                       | % edge pixels |
|-----------------------------|--------------:|
| Clean image                 | 19.19         |
| Noisy image                 | 71.72         |
| Median 3×3, then Sobel      | 14.79         |

![Sobel edge maps on the clean Boat image, the 15% salt-and-pepper image, and the image after a 3×3 median filter](images/sobel_noise_median.png)
*Edge maps at T = 100. The noise turns most of the image into false edges, and a 3×3 median filter before Sobel removes nearly all of them.*

## Key learnings

- **Variance does not measure fine detail.** Peppers has the higher variance (2902.73 against 1790.37), but Mandrill has far more texture: its mean Sobel magnitude is 117.22 against 47.34 for Peppers.
- **Pick the filter to suit the noise.** The 3×3 median filter gave the best PSNR on salt-and-pepper noise because it throws away the extreme 0 and 255 values rather than averaging them in. The Gaussian 5×5 filter was best on Gaussian noise at σ = 25, where averaging cancels zero-mean errors.
- **A larger kernel is not always better.** Going from a 3×3 to a 5×5 mean filter lowered PSNR in three of the four cases because of the extra blur. PSNR rose only for 15% salt-and-pepper noise.
- **Otsu needs a two-peaked histogram.** It separated object from background on Boat but produced a patchy result on single-peaked Moon and an arbitrary split on the evenly spread Gray21.
- **Remove noise before detecting edges.** Salt-and-pepper noise raised the share of edge pixels from 19.19% to 71.72%. A median filter before Sobel brought it back to 14.79%.

## Project structure

```
.
├── project.ipynb   # the full assignment: code, saved outputs and written answers (Parts A–E)
├── data/           # the five test images, in TIFF format
│   ├── 4.2.03.tiff       # Mandrill, 512×512 RGB
│   ├── 4.2.07.tiff       # Peppers, 512×512 RGB
│   ├── 5.1.09.tiff       # Moon surface, 256×256 grayscale
│   ├── boat.512.tiff     # Boat, 512×512 grayscale
│   └── gray21.512.tiff   # Gray21 step chart, 512×512 grayscale
├── images/         # plots taken from the notebook's saved outputs, used in this README
└── README.md
```

## How to run

The notebook was last run with **Python 3.12.10** (from the notebook metadata).

Libraries imported by the notebook:

- `numpy`
- `matplotlib`
- `Pillow` (imported as `PIL`)
- `math` and `random` (Python standard library)

Steps:

1. Clone the repository and change into its folder.
2. Install the dependencies:
   ```bash
   pip install numpy matplotlib pillow jupyter
   ```
3. Check that the images are in `data/` with the file names shown above. The notebook loads them with relative paths such as `data/4.2.07.tiff`, so it has to be started from the repository root.
4. Start Jupyter with `jupyter notebook project.ipynb` and run all cells from top to bottom.

The noise functions use fixed seeds, so their output should be the same on every run.

## Dataset

The notebook uses five standard test images: Peppers, Mandrill, Moon surface, Boat and Gray21.

The images come from the USC-SIPI Image Database (Miscellaneous volume): <https://sipi.usc.edu/database/database.php?volume=misc>

## Author

**Aryan Goyal**
B.E. Artificial Intelligence & Data Science, Thapar Institute of Engineering & Technology (TIET), Patiala

- GitHub: [AryanGoyal17](https://github.com/AryanGoyal17)
- LinkedIn: [linkedin.com/in/aryan-goyal17](https://www.linkedin.com/in/aryan-goyal17)
