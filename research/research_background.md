# Research background (beginner friendly)

## 1. Optical imaging
An optical imaging system collects light with optics (lenses or mirrors) and records it on a
detector, forming a picture. Here "light" includes visible and short-wave infrared radiation.

**Light and materials.** Light arriving at a surface is partly **reflected**, partly **absorbed**
and partly **transmitted**. The fraction reflected is the **reflectance**, and it changes with
wavelength. The causes are physical: pigments such as chlorophyll absorb blue and red light,
leaf cell structure scatters strongly in the near infrared, and water has absorption features in
the infrared. So different materials, or the same crop in a different condition, can have
different spectral responses.

A sensor does not measure reflectance directly. It measures **radiance**, which also depends on
the illumination, the atmosphere and the viewing geometry. The values in these scenes are
sensor digital numbers, not calibrated reflectance.

## 2. Hyperspectral imaging
A camera with red, green and blue filters records three broad bands. A **hyperspectral** imager
records many narrow, usually contiguous **bands**. A **wavelength** is the colour of light
expressed as a length (nanometres or micrometres); each band covers a small range of it.
Stacking one image per band gives a **cube**: Height x Width x Bands.

**Multispectral vs hyperspectral:** multispectral sensors have a handful of broader, often
separated bands; hyperspectral sensors have tens to hundreds of narrow ones. More bands can
separate materials that look alike in a few bands, which is why it helps material recognition.

AVIRIS records 224 bands from about 0.4 to 2.5 µm. In Indian Pines, bands affected by water
absorption were removed, leaving 200. Those removed bands leave gaps, so "band 104" and
"band 105" of the corrected cube need not be neighbours in wavelength.

## 3. Spectral information
One pixel is a vector `x = [x1, ..., xB]`. Plotting it against band gives its **spectral
signature**. Classes often differ in the level and shape of the curve. The signature is not a
fingerprint: within-class variation and **mixed pixels** (several materials inside one pixel;
Indian Pines pixels are about 20 m wide) make classes overlap.

## 4. Spatial information
**Neighbouring pixels** often belong to the same field. **Texture** is how values vary locally,
**edges** are sharp changes, **spatial context** is what surrounds a pixel, and **local
patterns** are recurring arrangements such as crop rows (only visible if the resolution allows).

## 5. Spectral-spatial learning
A model can learn patterns along wavelength (1-D convolution over a spectrum), patterns across
neighbouring pixels (2-D convolution over a patch), and combine the two. The hope is that
context resolves pixels whose spectra are ambiguous. It can also hurt, for example at field
boundaries, so this project tests it rather than assuming it.

## The curse of dimensionality
With many bands and few labelled pixels, classifiers can overfit; accuracy may even fall as
dimensions increase (Hughes, 1968). This motivates PCA and compact models.
