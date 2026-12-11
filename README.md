# Applied AI Solutions for Business and Technology<br>

**Student Name:** Rama Vidyaranya Kolasani<br>
**University:** Southwest Baptist University<br>
**Course:** 2026 Fall Term Applied AI: Sol Bus & Tech (CIS-5523)<br>

## Reflection

This course took me from the overall structure of a machine learning project to classical models, a neural network, and a text classifier. In each project I worked with real code, and I came away understanding why each step exists and how it affects the results, beyond just how to run it.

**What I learned and the machine learning lifecycle.** The end-to-end California housing project laid out the lifecycle I used in every later assignment: get the data, explore it, prepare it, train and compare models, fine-tune them, and finally evaluate on a test set that was kept aside. I then applied the same cycle to very different data: MNIST digit images (Classification, Dimensionality Reduction, Neural Networks), wine chemistry (Support Vector Machines), a noisy synthetic moons dataset (Decision Trees), and SMS text messages (Natural Language Processing). Seeing the same process hold up across numbers, images, and text helped me understand the lifecycle as a general way of working.

**Data preprocessing, cleaning, and feature engineering.** In the housing project, I worked through median imputation, one-hot encoding of categorical data, feature scaling, custom transformers (including a KMeans-based cluster-similarity feature), and `ColumnTransformer` pipelines that tie these steps together. The SVM project showed me the effect of skipping a step: `LinearSVC` did not converge on the unscaled Wine data, even with `max_iter` raised to one million, and it converged once `StandardScaler` was added. In the NLP project, preprocessing meant lowercasing, removing punctuation and stopwords, and turning each message into word counts with `CountVectorizer`. For the neural network, I scaled MNIST pixel values to the 0–1 range and split off a validation set.

**Algorithms explored.** I implemented Linear Regression, Decision Tree and Random Forest regressors, and an SVR (housing); `SGDClassifier`, `DummyClassifier` and `RandomForestClassifier` (MNIST classification); `LinearSVC` and a kernelized `SVC` (Wine); a Decision Tree classifier and a 1,000-tree majority-vote forest (moons); PCA, t-SNE, LLE, MDS and LDA (dimensionality reduction); and feed-forward neural networks in Keras (MNIST digits and SMS spam).

**Training, testing, and evaluation.** The Classification project changed how I read accuracy. My digit "5" detector scored about 90%, but a dummy classifier did almost as well because most images are not a "5". The confusion matrix, precision, recall, F1-score, and ROC/AUC gave me a much clearer picture. When I repeated the analysis for the digit "3", I found high accuracy and precision but noticeably lower recall, which showed me the precision-recall trade-off in my own results. In the NLP project, I judged the spam classifier with a classification report, a confusion matrix, and a table comparing actual and predicted labels for individual messages.

**Model optimization and performance evaluation.** I used `GridSearchCV` to tune a Decision Tree's `max_leaf_nodes`, `max_depth` and `min_samples_split`, and `RandomizedSearchCV` to tune the SVM's `C` and `gamma` and the SVR in the housing exercises. In the neural network project, I used an exponentially growing learning rate to find where the loss started to shoot up, picked a rate below that point, and trained with early stopping, model checkpoints, and TensorBoard curves. Two results stayed with me. In the Decision Trees exercise, 1,000 weak trees trained on only 100 samples each were combined by majority vote, so I saw why ensembles work. In Dimensionality Reduction, PCA made a Random Forest slower and less accurate on MNIST but sped up an `SGDClassifier` by roughly five times, so a technique has to be tested on each model instead of being assumed to help.

**Python libraries, tools, and frameworks used.**

- pandas and NumPy for data handling and numerical operations
- Matplotlib and Seaborn for plots, decision boundaries, learning curves, and confusion matrices
- scikit-learn for pipelines, preprocessing, models, cross-validation, hyperparameter search, and metrics
- SciPy for probability distributions and majority-vote predictions
- TensorFlow/Keras and TensorBoard for building, training, and monitoring neural networks
- NLTK, Hugging Face `datasets`, and `CountVectorizer` for the text classification project
- Graphviz and ipywidgets for the process flowchart and the interactive SMS classifier

**Skills developed and real-world relevance.** Through hands-on implementation, I practiced building preprocessing pipelines, choosing evaluation metrics that fit the data, tuning models without fooling myself (the SVM notebook notes that heavy tuning can slightly overfit the cross-validation folds), and explaining results in plain language. The assignments also asked me to connect each method to practical uses: SVMs for customer classification and review sentiment, Decision Trees for employee attrition and network-security monitoring, and neural networks for demand forecasting and fraud detection. These are academic assignments, not professional work, but they give me a working foundation for tackling prediction, classification, and text problems in a business setting.

## AI Statement

Throughout this course, I used Generative AI as a learning partner. It helped me work through new material more quickly, and I did not use it to skip the work. When an assignment introduced an unfamiliar idea, such as binary classification, the precision-recall trade-off, the difference between PCA and t-SNE, text preprocessing for Bag-of-Words, or how the layers of a neural network connect, I used AI to get a clear explanation and then checked it against my course material and my own notebook results.

AI also supported the technical side of my work. It helped me understand Python, scikit-learn and Keras code that I had not seen before, and in some assignments it helped me write parts of the code that I then adapted to fit my notebook. When my code failed, I used it to understand why the error happened and what a sensible fix would be, and I used it to interpret model outputs such as classification reports and confusion matrices.

The responsibility for the work stayed with me. I ran every piece of code myself, and every result, table and chart in my notebooks comes from that code and not from AI. I reviewed what AI suggested, tested it and changed it where needed, and I wrote my reflections and explanations in my own words. Using AI this way helped me understand the material more deeply, and I am confident that I can explain and reproduce the work I have submitted.

## Projects Completed in This Course

1. **Project 1 – Chapter 1: Machine Learning Review**<br>
   An end-to-end regression project on the California housing dataset, covering data exploration and visualization, a train/test split, imputation, one-hot encoding, scaling, custom transformers, and full preprocessing pipelines. Linear Regression, Decision Tree, and Random Forest models were compared with cross-validation, tuned with grid and randomized search, and evaluated on a test set. The exercises added an SVR with hyperparameter search, feature selection with `SelectFromModel`, a custom KNN-based transformer, and a from-scratch `StandardScaler` clone.<br>
2. **Project 2 – Chapter 3: Classification**<br>
   A binary classifier for the MNIST handwritten digits that detects the digit "5" with `SGDClassifier`, compared with a `DummyClassifier` baseline and a `RandomForestClassifier`. I evaluated it with cross-validation, confusion matrices, precision, recall, F1-score, threshold trade-offs, and ROC/AUC. I then repeated the full analysis for the digit "3", which taught me why accuracy alone can mislead when classes are imbalanced.<br>
3. **Project 3 – Chapter 5: Support Vector Machines**<br>
   A multiclass classifier for scikit-learn's Wine dataset (178 samples, 13 chemical features, 3 cultivators), starting with `LinearSVC`. It failed to converge until I standardized the features, which raised cross-validated accuracy from about 91% to about 97.7%. I then tuned a kernelized `SVC` with `RandomizedSearchCV` over `C` and `gamma`, tested it on held-out data, and plotted actual versus predicted classes.<br>
4. **Project 4 – Chapter 6: Decision Trees**<br>
   A Decision Tree classifier for the synthetic moons dataset (10,000 samples with noise), tuned with `GridSearchCV`, which selected a maximum depth of 6 and 17 leaf nodes. I then trained 1,000 trees on random 100-instance subsets and combined their predictions by majority vote to build a Random Forest-style ensemble. The assignment also covered Gini impurity, overfitting, and business uses in human resources and cybersecurity.<br>
5. **Project 5 – Chapter 8: Dimensionality Reduction**<br>
   MNIST experiments comparing `RandomForestClassifier` and `SGDClassifier` before and after PCA that preserves 95% of the variance. PCA slowed down and hurt the Random Forest, but it sped up the SGD classifier by roughly five times with a slight performance gain. I also projected 5,000 images to two dimensions with t-SNE and compared the result with PCA, LLE, MDS, and LDA, where t-SNE gave the clearest clusters.<br>
6. **Project 6 – Chapter 10: Artificial Neural Networks**<br>
   A deep multilayer perceptron for MNIST in TensorFlow/Keras, with a `Flatten` layer, two ReLU hidden layers (300 and 100 units), and a 10-unit softmax output. I used an exponentially increasing learning-rate callback to select a learning rate, then trained with `EarlyStopping`, `ModelCheckpoint`, and TensorBoard logging, reaching over 98% accuracy according to the notebook. I also wrote about the perceptron, the limitations of neural networks, and their business and technology applications.<br>
7. **Project 7 – Chapter 16: Natural Language Processing**<br>
   An SMS spam classifier trained on the `ucirvine/sms_spam` dataset from the Hugging Face Hub. I cleaned the messages (lowercasing, punctuation and stopword removal), converted them to Bag-of-Words features with `CountVectorizer`, and trained a Keras network with dropout layers. I evaluated it with a classification report and confusion matrix, then added a Graphviz process flowchart and an interactive ipywidgets box for classifying new messages.<br>

## Link to the Project Notebooks:<br>

All completed project notebooks are organized in my Google Drive portfolio folder.

[View All Project Notebooks on Google Drive](https://drive.google.com/drive/folders/17nYiwMYbczqI89izVej5FemzUTUhIad3?usp=sharing)

---

## Conclusion

This course changed the way I think about machine learning. Before it, I saw models as the main part of a project. Now I see that most of the work lies in the steps around the model: preparing the data, choosing a fair way to test it, and understanding what the results actually say.

Several moments from the projects will stay with me. A digit detector that scored about 90% accuracy was barely better than a dummy model. A linear SVM only worked once the features were scaled. A thousand weak trees voting together beat what I expected from any one of them. PCA sped up one model and slowed down another. Each of these taught me to test my assumptions instead of trusting a single number.

I am leaving the course with a solid base in Python, scikit-learn, TensorFlow/Keras and text processing, and with more confidence in explaining my results clearly. I look forward to applying these skills to real business problems and to continue learning in this field.

**Thank you for visiting my Applied AI Learning Portfolio!**
