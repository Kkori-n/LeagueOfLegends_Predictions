# Final project report

## Question
Can champion selections predict the winner of a ranked League of Legends match before gameplay begins? I also investigate whether more complex classifiers and additional draft information improve performance. A useful result must beat a simple majority-class predictor on unseen matches, not merely fit the training data.

## Data and preprocessing
The data come from [League of Legends Ranked Matches (Kaggle)](https://www.kaggle.com/datasets/paololol/league-of-legends-ranked-matches). The original dataset contains 184,069 matches; 161,078 belong to Ranked Solo/Duo (queue 420). Three ranked matches had incomplete participant records and one additional match had an invalid outcome because a participant label was missing. After validation, 161,074 matches remained, spanning November 21, 2016 through June 8, 2017 (UTC). The unit of observation is a match, not a participant. Blue won 82,894 matches (51.46%) and red won 78,180 (48.54%).

Participant slots 1–5 were assigned to blue and 6–10 to red, consistent with all 562 unambiguous first-blood matches checked. The first-blood data were used only to validate the team mapping, not as predictors. The `win` field supplies the outcome label; other in-game statistics do not enter the feature matrix. Each of 138 champion features is +1 when picked by blue, −1 when picked by red, and 0 otherwise. This avoids treating arbitrary champion IDs as ordered numerical values. The target `blue_win` is 1 for blue and 0 for red.

## Methods and evaluation
The majority baseline predicts the more frequent training class, irrespective of champion selections. Logistic regression estimates the probability of a blue win using the sigmoid of an intercept plus a weighted sum of signed champion features. Regularization constrains coefficient magnitudes; a larger C corresponds to weaker regularization. Its additive structure fits the sparse, low-dimensional representation and permits interpretation, but cannot directly learn nonlinear champion interactions. Random forest averages class probabilities from randomized decision trees, which can represent interactions, although sparse features and weak signals can make these patterns difficult to learn reliably.

The initial evaluation uses a stratified 80/20 match-level split (128,859 training and 32,215 testing matches), a fixed seed of 42, and five-fold stratified cross-validation on the training partition. Accuracy is the primary metric because the two classes are approximately balanced; precision, recall, F1 and confusion matrices provide complementary information. The positive class is blue. C was selected from 0.01, 0.1, 1 and 10 by mean validation accuracy; maximum tree depth was selected from 8, 16 and 24 with 100 trees, a minimum of 20 samples per leaf and square-root feature sampling. The selected settings were C=10 and depth=24. Six logistic regression feature configurations used the same match split and fixed C to compare champion picks, team-specific bans, signed spell counts and champion-position interactions. Recorded roles and positions are considered exploratory because their availability before gameplay is unverified.

A complementary chronological experiment trains on earlier matches and tests on later ones, using five expanding-window validation folds. Matches whose estimated completion times are unavailable or after the split boundary are excluded from the training portion (235 at the final split). The chronological test contains 32,215 matches, and the chronological training set contains 128,624. This reuses previously selected hyperparameters and is a retrospective evaluation rather than an independent prospective study.

## Results

| Model | Random test accuracy | Chronological test accuracy |
|---|---:|---:|
| Majority baseline | 51.46% | 51.72% |
| Logistic regression, picks | 54.71% | 54.54% |
| Random forest, picks | 53.69% | 53.65% |
| Logistic regression, picks + bans | 54.55% | N/A |
| Logistic regression, picks + spells | 55.09% | 54.47% |
| Logistic regression, picks + positions (exploratory) | 56.51% | N/A |
| Logistic regression, picks + bans + spells | 55.00% | N/A |
| Logistic regression, all features (exploratory) | 56.98% | 56.49% |

*Note: N/A indicates that the feature combination was not evaluated separately in the chronological experiments.*

Logistic regression outperformed the majority baseline by 3.24 percentage points on the random test set and random forest by about 1.02 points. Its four C values differed by only 0.0248 percentage points in mean validation accuracy, much smaller than the fold-to-fold variation. C=10 was retained by the original selection rule, not because it was demonstrated to be substantially superior. Forest validation accuracy improved as depth increased, but the training–validation gap widened from about 1.13 to 6.31 percentage points. The best depth was the largest tested, so the search does not establish a globally optimal forest.

Adding bans alone reduced random test accuracy by 0.16 percentage points. Adding summoner spells improved it by 0.38 points; picks plus spells was the best eligible pre-game feature configuration according to random-split cross-validation. The spell advantage did not persist on the chronological test, where the two logistic models differed by only 0.07 percentage points. Adding recorded positions improved random test accuracy by 1.80 points, and the all-feature configuration improved it by 2.27 points relative to picks alone. These latter results are exploratory, not confirmed pre-game improvements.

The majority baseline predicts every match as a blue win, yielding perfect blue recall but zero red recall. On the chronological test, picks-only logistic regression correctly classified 10,724 of 16,662 blue wins and 6,846 of 15,553 red wins (64.36% and 44.02% recall, respectively). Random forest had higher blue recall (76.79%) but much lower red recall (28.86%), explaining why its higher positive-class recall did not yield better overall accuracy. Ivern and Sona had relatively positive learned champion coefficients, while Ryze had a relatively negative coefficient. These are historical conditional associations, not causal estimates of champion strength.

## Limitations and conclusion
Player skill, champion mastery, communication, and execution are not represented in the pre-game features, so the models cannot explain much of the variation in actual outcomes. Recorded positions and roles may reflect gameplay rather than intended champion-select assignments; this potential leakage prevents treating the exploratory models as deployable pre-game predictors. In particular, irregular role-position combinations are present in the dataset, and 4.27% of participant records are mapped to UNKNOWN. The dataset is historical and 32,195 of the chronological test matches belong to patch 7.10; only 20 belong to patch 7.11. Thus the temporal test does not establish generalization to new patches or to modern League of Legends. The hyperparameter searches were limited, and the repeated use of this historical dataset means the chronological experiment is not fully independent of prior model selection. Small performance differences should not be interpreted as statistically established advantages without additional evaluation.

Overall, champion selections contain modest predictive information: both tested classifiers beat the majority baseline in both evaluation settings. Logistic regression was the stronger picks-only model among the configurations tested. Summoner spells offered a small improvement on the random split, whereas the larger apparent gains from position data require verification of pre-game availability. Champion selection alone is not sufficient for highly reliable match prediction.
