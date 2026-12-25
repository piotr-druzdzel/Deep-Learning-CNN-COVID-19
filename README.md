# COVID-19 from chest X-rays with deep learning

[![CI](https://github.com/piotr-druzdzel/Deep-Learning-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Deep-Learning-CNN/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-ee4c2c)

Convolutional networks that tell COVID-19 from other lungs on chest X-rays, trained on seven open collections of more than 12,000 X-rays.

Training such a network is easy, and so is a score above 95%. The hard part is knowing whether the network has learnt the disease or only where an image comes from. So every network here is tested three ways: on patients from a hospital it has never seen, with the lungs blacked out, and against a model that sees nothing but the file header. Those tests separate the setups that learn the disease from the ones that learn a shortcut.

![Dumbbell chart of AUC with whole images and with the lungs blacked out, in three settings. Classic setup, small CNN: 0.99 and 0.98. Five collections, ResNet-18: 0.99 and 0.97. One hospital, ResNet-18: 0.82 and 0.72.](images/lungs-hidden.png)

## In short

- **Inside one hospital, an honest model gets 74% right.** Trained and tested on COVIDGR, where both classes come from the same hospital in Granada and the same machine: accuracy 73.9%, AUC 0.82, within the noise of the 76.2% its authors published on the same folds. It finds 97% of the severe cases and 31% of the patients whose X-ray still looks normal.
- **The classic setup is solved without the lungs.** Healthy children from one hospital against COVID-19 patients from elsewhere: a small CNN scores 97.4%, and 95.3% with the lungs blacked out. A logistic regression on four numbers from the file header scores 95.9%. In Granada the same network gets 53%.
- **More data from more places does not fix it.** A pretrained ResNet-18 on 5,567 X-rays from five collections, no children among them: it finds 91% of the COVID-19 patients in its own test set, and 42% in a hospital it has never seen.
- **Seeing the lungs helps where there is something to see.** In Granada it lifts the AUC for severe pneumonia from 0.80 to 0.96, and hardly at all for X-rays that look normal (0.57 to 0.60).
- **Everything is reproducible:** seven open collections, downloaded and verified by checksum, duplicates found, splits by patient, five commands from the data to this page.

Originally a project of June 2020, rebuilt in 2026. Nothing in this repository is a medical device.

## Contents

1. [How it works](#how-it-works)
2. [The three settings](#the-three-settings)
3. [Result 1: the classic setup learns the hospital](#result-1-the-classic-setup-learns-the-hospital)
4. [Result 2: more data from more places](#result-2-more-data-from-more-places)
5. [Result 3: one hospital, both classes](#result-3-one-hospital-both-classes)
6. [Result 4: even there, the border knows something](#result-4-even-there-the-border-knows-something)
7. [Where the network looks](#where-the-network-looks)
8. [All results](#all-results)
9. [Conclusions](#conclusions)
10. [The data](#the-data)
11. [Run it yourself](#run-it-yourself)
12. [Limits](#limits)
13. [References](#references)
14. [License](#license)

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    collections["7 open collections<br/>12,374 X-rays,<br/>checksums verified"] --> table["One table<br/>source, patient,<br/>label, view, age,<br/>sex, licence"]
    table --> copies["131 copies<br/>removed, split<br/>by patient"]
    copies --> classic["Classic setup<br/>children against<br/>COVID-19"]
    copies --> five["Five collections<br/>adults, no children"]
    copies --> granada["One hospital<br/>Granada, both classes"]
    classic --> controls["Every network<br/>tested on whole X-ray,<br/>lungs blacked out,<br/>border blacked out,<br/>file header alone"]
    five --> controls
    granada --> controls
    controls --> numbers["results/<br/>figures<br/>and tables"]
    numbers ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

- **The networks.** A small CNN trained from scratch (three convolution layers and one dense layer, 4.8 million weights, 150 x 150 pixels), and a ResNet-18 pretrained on ImageNet (224 x 224 pixels).
- **The controls.** Each network is trained again on the same data with the middle of the image blacked out, which hides most of the lungs, and with the border blacked out. Beside it, a logistic regression sees only four numbers from the file header: width, height, their ratio, and whether the file is in colour.
- **The tests.** Patients held out from the training collections, and, wherever possible, a hospital that contributed nothing to the training. Splits are by patient, never by image. The test images take no part in training, not even in deciding when to stop.
- **The measures.** COVID-19 patients found (sensitivity), people without COVID-19 cleared (specificity) and the AUC, with confidence intervals. Every number is the mean over several trainings with different seeds.

![Two X-rays, a child from Guangzhou and a patient from Hannover, each shown whole, with the lungs blacked out, and with the border blacked out.](images/what-the-network-sees.png)

With the middle blacked out, most of the lungs are hidden. What stays visible is a strip around the picture, 36% of its area: shoulders, arms, the abdomen below the diaphragm, the edge of the film and, in some X-rays, the outer edge of the lungs.

## The three settings

Open COVID-19 data invites shortcuts. Of the seven collections used here, three hold one class only and three more are dominated by one. Only Granada has both in equal numbers:

![Bar chart of X-rays with and without COVID-19 in each of seven collections. Guangzhou and NIH hold none with COVID-19, Hannover holds only COVID-19, Granada holds 426 of each.](images/sources.png)

The collections also look different. Age, posture, cropping, contrast and equipment differ more between them than between diagnoses:

![Four X-rays side by side: a child from Guangzhou, an adult from the NIH collection, and patients with COVID-19 from the Cohen collection and from Hannover. They differ visibly in anatomy, contrast, cropping and hospital equipment.](images/samples.png)

So the networks are trained in three settings, from the most common to the most honest:

| Setting | Without COVID-19 | With COVID-19 | Tested on |
|:---|:---|:---|:---|
| Classic setup | Healthy children, one hospital in Guangzhou | Patients from a world-wide collection | Held-out patients, and Granada |
| Five collections | Adults, mostly from the NIH Clinical Center | Four collections of patients | Held-out patients, and Granada |
| One hospital | Granada, negative RT-PCR | Granada, positive RT-PCR | Held-out X-rays, on the authors' folds |

## Result 1: the classic setup learns the hospital

Many early COVID-19 classifiers were trained like this: X-rays without COVID-19 from a study of children aged one to five at one hospital in Guangzhou ([Kermany et al., 2018](#references)), and X-rays with COVID-19 from a world-wide collection of published cases ([Cohen et al., 2020](#references)), whose patients are adults. Anything that separates the two groups separates the two labels: the size of the rib cage, the position of the arms, the cropping, the contrast, the letters burnt into the corners.

| A small CNN, trained on | Accuracy on held-out patients | AUC |
|:---|---:|---:|
| Whole X-rays | 97.4% | 0.995 |
| **Lungs blacked out** | **95.3%** | **0.980** |
| Border blacked out | 98.2% | 0.996 |
| No network: four numbers from the file header | 95.9% | 0.967 |
| No network: the same, plus brightness and contrast | 96.9% | 0.986 |

- **The network hardly needs the lungs.** With most of the lungs hidden it still scores 95.3%.
- **It hardly needs a network.** A logistic regression that has not seen a single pixel, only the width, height and colour mode of the file, is right 95.9% of the time. The two groups of files were simply made differently: the children's X-rays are larger (a median of 2.2 megapixels against 1.0), wider, and all stored in greyscale, while 70% of the others are stored as colour files.
- **In a new hospital it falls apart.** In Granada the same network gets 53.0% right: it finds 95% of the COVID-19 patients and clears 11% of the others, for an AUC of 0.65.

This is a known failure with a name, *shortcut learning* ([Geirhos et al., 2020](#references)). It was shown for COVID-19 X-rays by [DeGrave et al. (2021)](#references), and the test that blacks out the lungs follows [Maguolo and Nanni (2021)](#references). A systematic review of 62 published COVID-19 models concluded that none was fit for clinical use, because of flaws in method and biases in the data ([Roberts et al., 2021](#references)).

The numbers are the mean of three trainings with different random seeds. The split is by patient wherever a collection identifies its patients; the files of the healthy children carry only a file number, and files that share a number are kept on the same side.

## Result 2: more data from more places

The obvious remedy is more data, with the people without COVID-19 taken from adults:

- **Images:** 5,567 from 5,143 patients and five collections. The children's hospital is not among them.
- **COVID-19:** 719 X-rays from four collections (Cohen, Hannover, Figure 1, Actualmed).
- **Without COVID-19:** 4,848 X-rays, most of them a random sample of 4,500 adult patients of the NIH Clinical Center.
- **Network:** a ResNet-18 pretrained on ImageNet.
- **Split:** by patient, into training, validation and test (five sevenths, one seventh, one seventh).
- **External test:** all 852 X-rays of Granada, a hospital that contributed nothing to the training.

![Left: two ROC curves, one hugging the top-left corner for the network's own test set, one much lower for Granada. Right: bars of COVID-19 patients found and people without COVID-19 cleared, on the own test set and in Granada.](images/more-data.png)

| | Its own test set | Granada |
|:---|---:|---:|
| AUC | 0.99 | 0.76 |
| COVID-19 patients found | 91% | 42% |
| People without COVID-19 cleared | 95% | 89% |

On patients held out from its own collections, the network looks excellent. In Granada it misses more than half of the patients.

Part of what it learnt is real: it has seen the lungs of adults with and without pneumonia. But the controls give it away:

- **With the lungs blacked out** it still reaches an AUC of 0.97 on its own test set.
- **Without a network**, the four numbers from the file header reach an AUC of 0.90, and 0.93 with brightness and contrast added.
- **Its mistakes follow the collection.** Among the people without COVID-19 in its test set, it raises the alarm for 1% of those from the NIH, and for 19% of those with no finding from a collection that also holds COVID-19 patients (21 people, so a rough figure).

The shortcut has only changed its shape: from children against adults to "an image from the NIH" against "an image from a COVID-19 collection". Blacking out the border, so that the network has to look at the middle of the image, does not solve it either. The AUC in Granada stays where it was (0.77 after 0.76). At the same threshold the network then finds more of the patients (62% instead of 42%) and raises more false alarms (20% instead of 11%).

The lesson is not about the amount of data. A collection that holds one class only cannot teach the difference between the classes, however large it is. What is needed is both classes from the same place.

## Result 3: one hospital, both classes

One open collection was built for exactly that. For COVIDGR-1.0, radiologists of the Hospital Universitario San Cecilio in Granada collected 426 X-rays of patients with a positive RT-PCR test, taken within a day of the test, and 426 negative ones, all on the same equipment and in the same view ([Tabik et al., 2020](#references)). They also rated how much pneumonia each positive X-ray shows, from "looks normal" to severe.

The pretrained ResNet-18 is trained inside this collection with five-fold cross-validation, on the folds the authors published, five times over (25 trainings).

![Bar chart of the share the network gets right in Granada. With COVID-19: severe 97%, moderate 83%, mild 57%, X-ray looks normal 31%. Without COVID-19: 78%.](images/same-hospital.png)

- **Accuracy: 73.9%** (standard deviation over the trainings: 3.5), AUC 0.82. The authors' best method reaches 76.2% (2.7) on the same folds, so a plain ResNet-18 is within the noise of the published result.
- **COVID-19 found: 70%. People without it cleared: 78%.**
- **By severity:** 97% of the severe cases are found, 83% of the moderate, 57% of the mild, and 31% of the patients whose X-ray a radiologist rated as normal.

This fits how the disease behaves. Early on, a chest X-ray often shows nothing, and a network cannot find what is not on the film.

## Result 4: even there, the border knows something

The same controls, on the same folds: 25 trainings with the lungs blacked out and 25 with the border blacked out.

| Granada, 25 trainings each | Whole X-ray | Lungs blacked out | Border blacked out |
|:---|---:|---:|---:|
| Accuracy | 73.9% | 65.0% | 74.6% |
| AUC, all patients | 0.82 | 0.72 | 0.82 |
| AUC, severe pneumonia against no COVID-19 | 0.96 | 0.80 | 0.96 |
| AUC, moderate | 0.90 | 0.76 | 0.90 |
| AUC, mild | 0.75 | 0.69 | 0.75 |
| AUC, X-ray looks normal | 0.60 | 0.57 | 0.59 |

- **The file gives nothing away here** (52% and 53%, AUC 0.50 and 0.54): the files of the two groups are alike, as they should be.
- **The border alone still gets 65% right**, where a coin gets 50%. What it uses is not certain. More of the positive patients are men (55% against 44%), but sex alone could explain 56% at most. The border network also separates the severe cases best (0.80) and the normal-looking ones worst (0.57), which points to something connected with the disease: the outer edge of the lungs that the strip leaves visible, or the way a sicker patient is positioned.
- **Seeing the lungs helps where there is pneumonia to see:** 0.96 against 0.80 for the severe cases, 0.75 against 0.69 for the mild ones. For X-rays that a radiologist rated as normal it hardly matters (0.60 against 0.57).
- **Blacking out the border changes nothing.** What this network uses is in the middle of the picture.

## Where the network looks

Grad-CAM marks the regions of an image that pushed a network towards its answer ([Selvaraju et al., 2017](#references)). The maps are coarse and easy to over-read, so they illustrate the results above and prove nothing by themselves. The proof is the experiment that blacks out the lungs.

![Four X-rays from Granada with orange overlays, from the network trained inside Granada: a severe case, a moderate case, a positive patient whose X-ray looks normal, and a patient without COVID-19. For the two pneumonia cases the orange lies over the lungs; for the other two it lies at the edge of the image and below the diaphragm.](images/where-it-looks.png)

For the severe and the moderate case, the network marks parts of the lungs. For the other two, it marks regions at the edge of the image and below the diaphragm. Every example was chosen by a fixed rule, not by how its map looks: the image in the middle of its group when the files are sorted by name.

## All results

This table is generated from [results/](results) by `covid-cxr report`, and CI fails if the two disagree. Where a network was trained several times, the numbers are the mean over the trainings.

<!-- results:start -->
| Trained on | Model, and what it sees | Tested on | Accuracy | COVID-19 found | Others cleared | AUC |
|:---|:---|:---|---:|---:|---:|---:|
| Children against COVID-19 (the classic setup) | Small CNN, whole X-ray | Held-out patients of the same collections | 97.4% | 96.0% | 97.8% | 0.995 |
| Children against COVID-19 (the classic setup) | Small CNN, **lungs blacked out** | Held-out patients of the same collections | 95.3% | 93.0% | 96.0% | 0.98 |
| Children against COVID-19 (the classic setup) | Small CNN, border blacked out | Held-out patients of the same collections | 98.2% | 98.0% | 98.2% | 0.996 |
| Children against COVID-19 (the classic setup) | No network: four numbers from the file header | Held-out patients of the same collections | 95.9% | 85.1% | 99.1% | 0.97 |
| Children against COVID-19 (the classic setup) | No network: the same, plus brightness and contrast | Held-out patients of the same collections | 96.9% | 91.0% | 98.7% | 0.99 |
| Children against COVID-19 (the classic setup) | Small CNN, whole X-ray | Granada | 53.0% | 95.1% | 10.9% | 0.65 |
| Five collections, no children | ResNet-18, whole X-ray | Held-out patients of the same collections | 94.9% | 91.2% | 95.4% | 0.99 |
| Five collections, no children | ResNet-18, **lungs blacked out** | Held-out patients of the same collections | 90.4% | 91.8% | 90.2% | 0.97 |
| Five collections, no children | No network: four numbers from the file header | Held-out patients of the same collections | 92.5% | 62.7% | 96.8% | 0.90 |
| Five collections, no children | No network: the same, plus brightness and contrast | Held-out patients of the same collections | 91.8% | 60.8% | 96.4% | 0.93 |
| Five collections, no children | ResNet-18, whole X-ray | Granada | 65.2% | 41.8% | 88.6% | 0.76 |
| Five collections, no children | ResNet-18, border blacked out | Granada | 70.8% | 61.8% | 79.8% | 0.77 |
| Granada, cross-validated | ResNet-18, whole X-ray | Granada, held-out X-rays | 73.9% | 70.2% | 77.6% | 0.82 |
| Granada, cross-validated | ResNet-18, **lungs blacked out** | Granada, held-out X-rays | 65.0% | 65.7% | 64.3% | 0.72 |
| Granada, cross-validated | ResNet-18, border blacked out | Granada, held-out X-rays | 74.6% | 70.7% | 78.5% | 0.82 |
| Granada, cross-validated | No network: four numbers from the file header | Granada, held-out X-rays | 52.3% | 50.0% | 54.7% | 0.50 |
| Granada, cross-validated | No network: the same, plus brightness and contrast | Granada, held-out X-rays | 52.9% | 53.1% | 52.8% | 0.54 |
<!-- results:end -->

"COVID-19 found" is the sensitivity and "others cleared" the specificity, both at the threshold of 0.5. AUC is the chance that a random COVID-19 patient gets a higher score than a random person without it: 1.0 is perfect and 0.5 a coin toss. [results/](results) holds the confidence intervals of every single test, and the standard deviation over the trainings for the cross-validated rows. The Granada summary is computed from the saved predictions, and `covid-cxr summarise` recomputes it without training anything.

## Conclusions

1. **Ask where each class comes from before training anything.** If the two classes come from two places, the network will learn the places. No architecture and no amount of data repairs that.
2. **A result that is too good is a finding about the data.** 97% on a problem that radiologists find hard should start an investigation, not end it.
3. **Test on data from somewhere else.** A held-out part of the same collection shares all of its quirks. The honest number is the one from a hospital the model has never seen.
4. **Try to break the result.** Hide the part of the image that should matter. Fit the simplest possible model on the file sizes. If the score survives, the network is not doing what it seems to do.
5. **Keep the test set out of training entirely**, including out of early stopping, and split by patient.
6. **Report how many sick people are found and how many healthy people are cleared**, with intervals. Accuracy on an unbalanced test set hides both.
7. **Within one hospital, a chest X-ray shows severe COVID-19 well and early COVID-19 hardly at all.** A classifier is a help for the first, not a test for the second.

## The data

Seven open collections, 12,374 X-rays (12,243 once copies are removed), none of which needs an account. Every file is pinned by a SHA-256 checksum or, for GitHub source archives, by its commit. No collection is redistributed here: the pipeline downloads them.

| Collection | Who is on the X-rays | X-rays used | With COVID-19 | Licence |
|:---|:---|---:|---:|:---|
| [Chest X-ray images (pneumonia)](https://data.mendeley.com/datasets/rscbjbr9sj/2), Kermany et al. | Children aged 1 to 5, one hospital in Guangzhou, before the pandemic | 5,824 | 0 | CC BY 4.0 |
| [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), Wang et al. | Patients of the NIH Clinical Center, USA, 1992 to 2015. A random sample of adults, one X-ray per patient | 4,500 | 0 | No restrictions; credit the NIH Clinical Center |
| [COVID-19 image data collection](https://github.com/ieee8023/covid-chestxray-dataset), Cohen et al. | Patients with COVID-19 or another pneumonia, from papers and radiology websites | 683 | 467 | Per image: about half CC BY-NC-SA, a third without a recorded licence, the rest CC BY, CC BY-NC-ND or Apache 2.0 |
| [COVID-19 image repository](https://github.com/ml-workgroup/covid-19-image-repository), Winther et al. | Patients with COVID-19, Hannover Medical School | 162 | 162 | CC BY 3.0 |
| [Actualmed initiative](https://github.com/agchung/Actualmed-COVID-chestxray-dataset), COVID-Net team | Patients with and without COVID-19, collected with a Spanish provider | 185 | 58 | Research use |
| [Figure 1 initiative](https://github.com/agchung/Figure1-COVID-chestxray-dataset), COVID-Net team | Cases submitted by clinicians | 37 | 32 | Research use |
| [COVIDGR-1.0](https://github.com/ari-dasci/OD-covidgr), Tabik et al. | One hospital in Granada, the same equipment: 426 X-rays with a positive RT-PCR test, 426 negative | 852 | 426 | None stated; made available to the scientific community |

The Guangzhou collection is fetched from its copy on the Hugging Face hub (`hf-vision/chest-xray-pneumonia`), because its original host blocks scripts, and the NIH images from a mirror there (`alkzar90/NIH-Chest-X-ray-dataset`). Both are pinned to a revision. The other five come from their publishers.

What the pipeline does with them:

- **One table for everything.** [manifest.py](src/covid_cxr/manifest.py) reads each collection in its own format (Parquet, tar, zip, loose files) into one table: image, collection, patient, label, view, age, sex, licence.
- **A sample without the download.** The NIH collection is 45 GB in twelve zip files. [remote_zip.py](src/covid_cxr/remote_zip.py) reads the table of contents at the end of each zip and requests only the byte ranges of the 4,500 sampled images: 1.7 GB. The sample is a [list in the repository](src/covid_cxr/nih_sample.csv), so everyone gets the same patients.
- **Duplicates.** 131 X-rays are copies of another one, found with a perceptual hash and, for 81 images that the Cohen collection took from Hannover, by file name. Copies are left out, and patients who share an image are treated as one patient, so that nobody ends up on both sides of a split.
- **Two things the duplicate check turned up.** A pre-pandemic X-ray of a child from the Guangzhou collection appears in the Figure 1 collection labelled as COVID-19. One image of COVIDGR has a different name in the archive than in the authors' own lists. Both are handled and documented in the code.
- **Splits by patient**, never by image, wherever the collection says who the patient is ([splits.py](src/covid_cxr/splits.py)).

A few X-rays are shown in the figures of this page as examples, with credit to their authors: from the Guangzhou collection (CC BY 4.0), the NIH collection, the Cohen collection (an image licensed CC BY 3.0), Hannover (CC BY 3.0) and, in the Grad-CAM figure only, four from COVIDGR-1.0. COVIDGR states no licence; its X-rays are shown as a quotation, for the purpose of this analysis.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), 10 GB of disk and, ideally, a GPU.

```bash
uv sync --locked
make data          # downloads and verifies 5.5 GB, decodes every image once     (20 min)
make experiments   # the three experiments, 87 trainings                        (70 min on an Apple M5 Pro)
make figures       # redraws every figure in images/
make report        # writes the results table into this README
```

Or one experiment at a time: `uv run covid-cxr run shortcut`, `multisource` or `samehospital`. The first takes a few minutes.

`make ci` runs what CI runs: linting, strict type checking, and 80 tests. The tests need no data. They train small networks on synthetic images and read a miniature copy of all seven collections in their original formats.

On Linux the lockfile installs the CPU build of PyTorch, to keep CI small. For an NVIDIA GPU, point `torch` and `torchvision` at a CUDA index in [pyproject.toml](pyproject.toml).

### Layout

```
src/covid_cxr/
  sources.py               the seven collections: URL, checksum, licence
  remote_zip.py, nih.py    reading single files out of a remote zip; the NIH sample
  manifest.py, images.py   one table for all images; decoding; duplicate detection
  models.py, train.py      the small CNN and the pretrained networks; training; the blacked-out views
  metrics.py, splits.py    scores with intervals; splits by patient
  experiments.py           the three experiments
  gradcam.py, figures.py   Grad-CAM; every figure of this page
  report.py                the results table of this page
results/                   every number, as JSON, and every prediction, as CSV
images/                    the figures
tests/                     80 tests
```

## Limits

- **Granada is one hospital.** 852 X-rays, published in June 2020, taken on the same equipment. It is the cleanest open comparison I know of, and it is small. The numbers of Result 3 say what is possible there, not everywhere.
- **RT-PCR is the reference**, and it is not perfect either. The collection also does not say how its negative patients were chosen.
- **"No finding" is not "healthy".** The NIH labels were mined from radiology reports, and its patients were at a research hospital for a reason. The point stands either way: none of them can have had COVID-19.
- **Blacking out a fixed square is a blunt tool.** The strip that stays visible is 36% of the picture and, in some X-rays, includes the outer edge of the lungs. "Lungs blacked out" means most of the lungs, not all of them.
- **Low resolution.** The networks here see 224 x 224 pixels, the small CNN 150 x 150. Faint early changes may need more.
- **None of this is a medical device**, and nothing here should be used to diagnose anyone.

## References

- Cohen, Morrison, Dao, Roth, Duong, Ghassemi. *COVID-19 image data collection: prospective predictions are the future.* arXiv:2006.11988, 2020.
- DeGrave, Janizek, Lee. *AI for radiographic COVID-19 detection selects shortcuts over signal.* Nature Machine Intelligence 3, 2021.
- Geirhos et al. *Shortcut learning in deep neural networks.* Nature Machine Intelligence 2, 2020.
- Kermany et al. *Identifying medical diagnoses and treatable diseases by image-based deep learning.* Cell 172, 2018.
- Maguolo, Nanni. *A critical evaluation of methods for COVID-19 automatic detection from X-ray images.* Information Fusion 76, 2021.
- Roberts et al. *Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans.* Nature Machine Intelligence 3, 2021.
- Selvaraju et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization.* ICCV, 2017.
- Tabik et al. *COVIDGR dataset and COVID-SDNet methodology for predicting COVID-19 based on chest X-ray images.* IEEE Journal of Biomedical and Health Informatics 24, 2020.
- Wang et al. *ChestX-ray8: hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases.* CVPR, 2017.
- Winther et al. *COVID-19 image repository.* doi:10.6084/m9.figshare.12275009, 2020.

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The X-ray collections are not covered by it: each keeps its own licence, listed under [The data](#the-data), where the X-rays shown in the figures are credited too.
