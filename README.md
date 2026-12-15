# Deep Learning Final Project
**Student:** Kalashnikova Viktoriya  
**Student ID:** 25MD0173  
**Educational program:** Data science

## 1. Research question

How much macro-F1 does a nut and dried-fruit classifier trained on five public datasets lose on my own phone photos, and can it recognise when it is unsure?



## 2. Classes and labelling rules

8 classes: almond, cashew, peanut, pistachio, hazelnut, walnut, raisin, fig.

Each nut and dried fruit is considered as one class. In-shell and shelled nuts of one kind are considered as one class (in-shell peanut and shelled peanut -> peanut), the same applies for different cultivars (almond Mamra and almond Sanora -> almond) and colours (black and white raisins -> raisin).

| Class | Form in test set|
|--|--|
| Almond | kernel |
| Cashew | kernel |
| Peanut | in-shell and kernel |
| Pistachio | in-shell and kernel |
| Hazelnut | in-shell and kernel |
| Walnut | in-shell |
| Raisin | whole (dark and light)|
| Dried fig | whole |

One class per photo, 1 to 15 pieces. No mixes, halves, crushed, coated or flavoured items.


## 3. Data sources

### Training and validation data

- Dry Fruit (CC BY 4.0) [https://data.mendeley.com/datasets/yfhgn8py5f/1] 

    1. Choudhary, Chetan; Kale, Atharva ; Rajput, Jaideep; Meshram, Vishal; Meshram, Vidula (2023), “Dry Fruit Image Dataset”, Mendeley Data, V1, doi: 10.17632/yfhgn8py5f.1


- AllerNuts (CC BY 4.0) [https://data.mendeley.com/datasets/3gtbxvgm5f/1]

    1. Mamun, Sajib Bin; Akter, Mashreka; Ahad, Dr. Md. Taimur; Saha, Pranta ; Nirob, Md Asraful Sharker (2024), “AllerNuts: Dataset for Identifying Allergenic Nuts via Image Classification”, Mendeley Data, V1, doi: 10.17632/3gtbxvgm5f.1


- Hazelnuts (CC BY 4.0) [https://data.mendeley.com/datasets/dvvx6kst3f/2]

    1. Güneş, Engin (2022), “Hazelnuts”, Mendeley Data, V2, doi: 10.17632/dvvx6kst3f.2


- Pistachio Image Dataset (CC BY 4.0) [https://data.mendeley.com/datasets/h7pf57cgg9/1]

    1. Koklu, Murat (2022), “Pistachio Image Dataset”, Mendeley Data, V1, doi: 10.17632/h7pf57cgg9.1
        
    2. OZKAN IA., KOKLU M. and SARACOGLU R. (2021). Classification of Pistachio Species Using Improved K-NN Classifier. Progress in Nutrition, Vol. 23, N. 2, pp. DOI:10.23751/pn.v23i2.9686.  (Open Access) https://www.mattioli1885journals.com/index.php/progressinnutrition/article/view/9686/9178

    3. SINGH D, TASPINAR YS, KURSUN R, CINAR I, KOKLU M, OZKAN IA, LEE H-N., (2022). Classification and Analysis of Pistachio Species with Pre-Trained Deep Learning Models, Electronics, 11 (7), 981. https://doi.org/10.3390/electronics11070981. (Open Access) 


- Walnut 4-Class [http://muratkoklu.com/datasets/Walnut_4Class_Image_Dataset.zip]

    1. Yılmaz B. Exploring Deep Learning Approaches for Walnut Phenotype Variety Classification. Int J Food Sci. 2025 Mar 18;2025:9677985. doi: 10.1155/ijfo/9677985. PMID: 40134410; PMCID: PMC11936522.

For Walnut 4-Class licence is not stated — dataset is used for training only, not redistributed. No dataset images are committed. Sent email to author with request for approval on 15.12.2026.

### Splits 
Train/validation split by physical object or capture session, not by image (Hazelnuts by nut_id, AllerNuts by capture time); near-duplicates removed across all sources before splitting.


### Test set

Test set will be gathered manually with own phone photos. For each class, nuts and dried fruits were purchased in the same form as in the train data. For each class, nuts were taken from 2–3 different origins (bazaar, supermarket, marketplace). The photos will be taken under different lighting conditions, with different backgrounds, and with a different number of objects. The photos will not contain GPS coordinates, people, or faces in the frame.

The parameters of the photos as follows:
| Column | Values |
|--|--|
| file | file name of the photo |
| class | type of nut / dried fruit |
| form | shell / kernel / na (for raisins and figs)|
| variety | dark / light (for raisins) / na |
| count | 1 / 2-5 / 6-10 / 11-15 |
| light | daylight / warm_lamp / cool_lamp / dim / flash |
| background | table / plate / cloth / palm / paper / package |
| angle	| top / side / close |
| origin | bazaar / supermarket / marketplace / home |
| session | ID of photo session, photo session - several photos of one object made in a row |

For test dataset about 360 photos: ~30 per class–form combination (12 combinations; classes with two forms get ~60). All photos will be taken at home; origin records where each batch of items came from. The test set will be committed before any training and never changed afterwards.


## 4. Hypotheses

- **H1. Main comparison.** On my phone photos, the fine-tuned pretrained model (ResNet-18) achieves higher macro-F1 than the from-scratch CNN. Confirmed if the paired-bootstrap 95% CI of the difference is above 0 for each of the 3 seeds.

- **H2. Domain drop.** Both models lose macro-F1 from validation to phone photos, and the drop is smaller for the fine-tuned model. Confirmed if (a) the bootstrap 95% CI of the drop is above 0 for both models, and (b) the CI of (drop of from-scratch − drop of fine-tuned) is above 0. Validation and phone sets are resampled independently.

- **H3. Calibration.** Both models are overconfident on phone photos, and temperature scaling fitted on validation helps less on phone photos than on validation. Confirmed if (a) on phone photos mean confidence is higher than accuracy (bootstrap CI of the gap above 0), and (b) the relative ECE reduction after temperature scaling, (ECE_before − ECE_after) / ECE_before, is smaller on phone photos than on validation.

- **H4. Selective prediction.** A confidence threshold is chosen on validation so that accuracy on answered images is 95%. Applied to phone photos, the same threshold gives lower accuracy and lower coverage. Confirmed if (a) the upper bound of the bootstrap 95% CI of phone accuracy at this threshold is below 95%, and (b) phone coverage is lower than validation coverage (CI of the difference above 0).


### Extra hypotheses
- **E1. Background randomisation.** Each source has its own background: green (Dry Fruit), white (AllerNuts), black (Pistachio, Walnut), wooden board (Hazelnuts). Training with segmented objects pasted on random backgrounds, plus resolution and colour augmentation, improves phone macro-F1 compared with standard augmentation, with the same model, steps and seeds. Confirmed if the paired-bootstrap CI of (phone macro-F1 with background randomisation − phone macro-F1 with standard augmentation) is above 0 for each of the 3 seeds.

- **E2. Source shortcut.** A linear probe on penultimate features predicts the source dataset within classes that have two sources (almond, cashew) with accuracy above 80% (chance 50%). Background randomisation lowers this accuracy by at least 10 percentage points.

- **E3. Where it breaks.** The largest per-class drop will be for hazelnut, because its training images come from one source with one background. Confirmed if hazelnut has the largest drop in per-class F1 from validation to phone photos among the 8 classes. Per-condition macro-F1 (light, background, form, count) is reported with bootstrap CIs as exploratory analysis. For peanut, pistachio and hazelnut, recall is compared between in-shell and kernel photos with bootstrap CIs (exploratory). For pistachio, form and source coincide, so the two cannot be separated.


## 5. Planned evaluation

- macro-F1 
- domain drop with bootstrap CI 
- ECE and reliability diagram 
- coverage–accuracy curve 
- failure gallery of at least 12 errors 
- 3 seeds
- all choices on validation only