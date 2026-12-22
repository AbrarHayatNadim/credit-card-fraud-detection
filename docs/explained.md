# start | Start here | শুরু

## The whole project in one minute · এক মিনিটে পুরো প্রকল্প
**Say:** Banks see hundreds of thousands of card payments, and only a tiny part is fraud. In 2019 I compared seven machine learning methods to find that tiny part. In 2026 I rebuilt the study and tested it the way a bank would really use it. The main lesson: a model that looks 97% precise on balanced data was only 8% precise on real traffic, until I changed how it was trained and tested.
**Concept:** This is a yes/no question asked for every payment: fraud or legitimate? It is called binary classification. The hard part is not the question. It is that fraud is very rare.
**Example:** A shopkeeper takes 579 notes and about one is fake. If he says "all are real" without looking, he is right 578 times. But he never catches the fake one, so being right that often means nothing.
**বাংলা:** ব্যাংকে লাখ লাখ লেনদেনের মধ্যে জালিয়াতি খুব অল্প। ২০১৯ সালে আমি সাতটা পদ্ধতি তুলনা করেছি, ২০২৬ সালে আবার করেছি ব্যাংকের আসল নিয়মে। দোকানদারের ৫৭৯টা নোটের একটা জাল। না দেখেই "সব আসল" বললে ৫৭৮ বার ঠিক, কিন্তু জালটা কখনো ধরা পড়ে না।

## The story in six steps · ছয় ধাপে গল্প
| Step | What I did | Everyday version |
|---|---|---|
| 1. Data | Took 284,807 real card payments, 492 of them fraud | Collect the notes |
| 2. Features | Used 28 hidden columns, amount and hour | Decide what to look at: paper, colour, thread |
| 3. Balance | 2019: kept all 492 frauds and 492 random legitimate ones | Practise with half real, half fake notes |
| 4. Train | Taught seven methods with these examples | Train seven new cashiers |
| 5. Test | Counted right and wrong answers on unseen payments | Give each cashier notes they have not seen |
| 6. Real test | 2026: tested on the last hours, with the real tiny share of fraud | Put the cashier in the real shop |
**বাংলা:** ছয় ধাপ: তথ্য নেওয়া, কী কী দেখব ঠিক করা, দুই দল সমান করা, শেখানো, পরীক্ষা, তারপর আসল দোকানে বসানো। ক্যাশিয়ারকে জাল নোট চেনানোর মতোই।

## Four words to know first · আগে চারটা শব্দ
| Word | Meaning | Here |
|---|---|---|
| Positive | What we are looking for | A fraud |
| Alert | The model says "fraud, please check" | One job for an analyst |
| False alarm | An alert on an honest payment | An angry customer |
| Missed fraud | A fraud with no alert | Lost money |
**Ask:** Why is fraud called "positive"? It sounds bad. || As in a medical test: positive means "we found what we were looking for", not "good".
**বাংলা:** "পজিটিভ" মানে ভালো নয়, মানে যা খুঁজছি তা পাওয়া গেছে, ডাক্তারি পরীক্ষার মতো। এখানে পজিটিভ মানে জালিয়াতি।

# data | Data | তথ্য

## What the data is · তথ্যটা কী
**Say:** It is a public dataset from the Université Libre de Bruxelles and the company Worldline. It holds 284,807 card payments made by European cardholders over two days in September 2013. 492 are fraud, which is 0.17%.
**Concept:** Supervised learning needs examples with known answers. Each payment here already carries its answer, called the label: 1 for fraud, 0 for legitimate.
**Example:** A box of 284,807 exam papers that are already marked. The model studies the marked papers, then marks new ones.
**Ask:** Did you collect this data? || No. Real card data is confidential, so I used the standard public benchmark. Many fraud studies use it, which makes results easier to compare.
**Ask:** What are its limits? || Only two days, from 2013, and the original columns are hidden. So it can't show how fraud changes over months.
**বাংলা:** এটা সবার জন্য খোলা তথ্য: ইউরোপের কার্ডের দুই দিনের ২,৮৪,৮০৭টা লেনদেন, তার ৪৯২টা জালিয়াতি। প্রতিটার উত্তর আগেই লেখা: ১ মানে জালিয়াতি, ০ মানে ঠিক। যেন আগেই নম্বর দেওয়া খাতার বাক্স।

## How the data is represented · তথ্য কীভাবে সাজানো
**Say:** It is a table. Each row is one payment and each column is one fact about it. There are 31 columns: Time, V1 to V28, Amount and Class.
| Column | Meaning | Invented example |
|---|---|---|
| Time | Seconds since the first payment in the file | 90,000 |
| V1 to V28 | 28 numbers made from hidden facts | -1.36, 0.42, ... |
| Amount | How much was paid | 88.35 |
| Class | The answer: 1 fraud, 0 legitimate | 0 |
**Concept:** A model can only read numbers. So each payment becomes a list of 30 numbers, called a feature vector, and Class is the answer it must guess.
**Example:** A tailor does not write "a tall man". He writes chest 40, waist 34, sleeve 24. A payment becomes a list of measurements in the same way.
**Ask:** What does a row look like to the model? || 30 numbers: V1 to V28, the log of the amount, and the hour. The function xy() splits the table into these numbers (X) and the answers (y).
**বাংলা:** তথ্যটা একটা টেবিল। এক সারি মানে এক লেনদেন, এক কলাম মানে তার একটা তথ্য। দর্জি যেমন "লম্বা মানুষ" না লিখে বুক ৪০, কোমর ৩৪ লেখেন, তেমনি প্রতিটা লেনদেন হয়ে যায় ৩০টা সংখ্যার তালিকা।

## Why fraud being rare is the main problem · জালিয়াতি বিরল হওয়াই আসল সমস্যা
![explained/sampling.png | Orange is fraud. On the left is real life: about one in 579. On the right is the balanced sample of 2019.]
**Say:** Only 0.17% of payments are fraud. This is called class imbalance. It breaks accuracy as a measure, and it makes learning hard because the model sees very few frauds.
**Concept:** A model tries to be right most often. If 99.83% of the answers are "legitimate", always saying "legitimate" is an easy way to be right and completely useless.
**Example:** Looking for one friend in a stadium. Pointing at anyone and saying "not my friend" is almost always correct, but you never find him.
**বাংলা:** জালিয়াতি মাত্র ০.১৭%। মডেল যদি সবসময় "ঠিক আছে" বলে, ৯৯.৮৩% বার ঠিক, তবু কোনো কাজের নয়। স্টেডিয়ামে এক বন্ধুকে খোঁজার মতো: যাকে দেখি তাকেই "এ বন্ধু নয়" বললে প্রায় সবসময় ঠিক, কিন্তু বন্ধুকে আর পাওয়া হয় না।

# features | Features | বৈশিষ্ট্য

## PCA: where V1 to V28 come from · পিসিএ: V1 থেকে V28 কোথা থেকে
![explained/pca.png | Practice data. PCA turns the picture so that V1 follows the longest direction and V2 holds what is left.]
**Say:** The bank did this step, not me. It took the private facts about each payment and mixed them into new columns with PCA, so nobody can read the originals. I received V1 to V28 and used them as they are.
**Concept:** PCA means principal component analysis. It finds the direction in which the data spreads most and calls it component 1. Component 2 is the next direction, at a right angle to the first, and so on. Each new column is a weighted mix of all the old ones, and the new columns do not repeat each other.
**Example:** Photograph a long pencil from its tip and you see a dot. Turn it sideways and you see the whole pencil. PCA turns the data to the side that shows the most.
**Ask:** What does V14 mean in real life? || Nobody outside the bank can say. It is a mix of hidden columns. I can say V14 separates fraud well, but not why.
**Ask:** So did you do feature extraction? || The PCA part was done by the bank. My own part was the log of the amount, the hour of day, and scaling.
**বাংলা:** এই কাজটা ব্যাংক করেছে, আমি নয়। গোপন তথ্যগুলো মিশিয়ে নতুন ২৮টা কলাম বানিয়েছে, যাতে আসলটা কেউ জানতে না পারে। পেনসিলের আগা থেকে ছবি তুললে শুধু একটা বিন্দু, পাশ থেকে তুললে পুরো পেনসিল। পিসিএ তথ্যকে এমন দিকে ঘোরায়, যেখান থেকে সবচেয়ে বেশি দেখা যায়।

## Log of the amount · টাকার লগ
![explained/log.png | The mean and the largest amount are real values from the dataset. The log brings them onto one readable scale.]
**Say:** Most payments are small and a few are huge: the mean is about $88 and the largest is $25,691. I used log(1 + Amount) so the huge ones do not drown the rest.
**Concept:** A log cares about "how many times bigger", not "how much more". The 1 is added because the log of 0 does not exist, and some payments are $0.
**Example:** Draw an ant and an elephant on the same page at true scale and the ant disappears. The log is a drawing where both can be seen, and the elephant is still bigger.
**Made by:** `load()` in `src/fraud/data.py`, with `np.log1p`. In 2019 the amount was scaled instead; the log is part of the 2026 version.
**বাংলা:** বেশিরভাগ লেনদেন ছোট, কয়েকটা বিশাল। এক পাতায় আসল মাপে পিঁপড়া আর হাতি আঁকলে পিঁপড়া দেখাই যায় না। লগ নিলে দুটোই দেখা যায়, হাতি তবু বড়ই থাকে। $৮৮ হয় ৪.৪৯, আর $২৫,৬৯১ হয় ১০.১৫।

## Hour of the day · দিনের ঘণ্টা
**Say:** Time is given in seconds from the first payment. I turned it into an hour from 0 to 24, because fraud may be more common at quiet times.
**Concept:** One day has 86,400 seconds. Divide by it and keep only the remainder (this is "modulo"), then divide by 3,600 to get hours. So the same hour on day 1 and day 2 gets the same number.
**Example:** 90,000 seconds is one day plus 3,600 seconds, so the hour is 1. A clock does the same: after 24 it starts again.
**Made by:** `load()` in `src/fraud/data.py`. The true clock time was not published, so this hour is approximate.
**Ask:** Did the hour help? || Hardly. In the feature importance test its value was about zero for the random forest. The V columns already carried most of the information.
**বাংলা:** সময় দেওয়া আছে সেকেন্ডে। এক দিনে ৮৬,৪০০ সেকেন্ড। ৯০,০০০ সেকেন্ড মানে এক দিন আর এক ঘণ্টা, তাই ঘণ্টা ১। ঘড়িও ২৪-এর পর আবার শুরু হয়। তবে এই তথ্য মডেলকে তেমন সাহায্য করেনি।

## Scaling · একই মাপে আনা
**Say:** Some methods compare columns with each other, so I put the columns on the same scale: average 0 and spread 1.
**Concept:** For each column, subtract the average and divide by the standard deviation. Without this, a column with large numbers wins only because its numbers are large.
**Example:** One student gets 80 out of 100, another 9 out of 10. You can't compare 80 with 9 until both are on the same scale.
**Made by:** `StandardScaler()` for LR, KNN and SVM. Tree methods do not need it, because they only ask "above or below?".
**বাংলা:** একজন ১০০-তে ৮০, আরেকজন ১০-এ ৯। একই মাপে না আনলে ৮০ আর ৯ তুলনা করা যায় না। তাই সব কলামের গড় ০ আর ছড়ানো ১ করা হয়।

## Outlier removal (2019 only) · খুব আলাদা মান বাদ (শুধু ২০১৯)
![explained/boxplot.png | How to read a box plot. Values far outside the box are drawn as dots.]
**Say:** In 2019 we removed extreme values in the most related columns, using 2.5 times the IQR. In 2026 I did not, because in fraud the extreme value is often the fraud itself.
**Concept:** Sort the values. The box holds the middle half, and its width is the IQR. Values more than 2.5 box widths outside the box count as outliers.
**Example:** In the picture the box goes from 3.25 to 7.75, so the IQR is 4.5. The upper limit is 7.75 + 2.5 x 4.5 = 19. The value 24 is above 19, so it would be removed.
**Ask:** Was removing outliers a mistake? || For training it can be reasonable. For testing it is a problem: it takes away hard cases, so the scores look better than they will be in real life.
**বাংলা:** ২০১৯ সালে খুব আলাদা মান বাদ দেওয়া হয়েছিল। ২০২৬ সালে দিইনি, কারণ জালিয়াতির বেলায় অদ্ভুত মানটাই অনেক সময় আসল জালিয়াতি। ক্লাসের সবচেয়ে কঠিন প্রশ্ন বাদ দিয়ে পরীক্ষা নিলে নম্বর তো ভালো আসবেই।

# methods | Methods | পদ্ধতি

## Undersampling: making it half and half · সংখ্যা কমিয়ে সমান করা
**Say:** In 2019 I kept all 492 frauds and picked 492 legitimate payments at random. That gave 984 payments, half and half, so the models could not win by always saying "legitimate".
**Concept:** Undersampling throws away most of the big group. It is fast and simple, but 283,823 legitimate payments are never used, and the sample no longer looks like real life.
**Example:** To teach a child cats and dogs, you show 10 cats and 10 dogs, not 10 cats and 5,000 dogs. That is fine for teaching. It is wrong to then believe that half of all animals are cats.
**Made by:** `balanced_undersample()` in `src/fraud/data.py`.
**Ask:** Why not create more frauds instead, with SMOTE? || That is possible. SMOTE makes artificial frauds between real ones. In 2026 I chose class weights: keep all the data, and make a mistake on a fraud count more.
**বাংলা:** ৪৯২টা জালিয়াতি সব রেখে ৪৯২টা ঠিক লেনদেন এলোমেলোভাবে নেওয়া হয়েছে, মোট ৯৮৪। বাচ্চাকে শেখাতে ১০টা বিড়াল আর ১০টা কুকুর দেখানো ভালো। কিন্তু তাই বলে দুনিয়ার অর্ধেক প্রাণী বিড়াল নয়।

## How the tests were split · পরীক্ষা কীভাবে ভাগ করা
![explained/splits.png | Left: every part is tested once. Right: learn from the past, test on the future.]
**Say:** For 2019 I used cross-validation: cut the data into 10 parts, train on 9, test on 1, and repeat 10 times. In 2026 I split by time, because a bank always trains on the past and predicts the future.
**Concept:** Never test on what was used for learning. Cross-validation gives a steady score from little data. A time split is stricter, because the model cannot learn from later payments.
**Example:** Cross-validation is ten friends who take turns being the examiner. A time split is studying last year's papers and then sitting this year's exam.
| 2026 part | Payments | Frauds | Used for |
|---|---|---|---|
| Train, hours 0 to 36.9 | 199,364 | 384 | learning |
| Tune, hours 36.9 to 40.3 | 28,481 | 33 | choosing the cut-off |
| Test, hours 40.3 to 48 | 56,962 | 75 | the final score, once |
**বাংলা:** যা দিয়ে শেখানো হয়েছে, তা দিয়ে পরীক্ষা নয়। ২০১৯: দশ বন্ধু পালা করে পরীক্ষক। ২০২৬: গত বছরের প্রশ্ন পড়ে এ বছরের পরীক্ষা, মানে অতীত থেকে শিখে ভবিষ্যৎ বলা।

## The seven methods side by side · সাত পদ্ধতি পাশাপাশি
![explained/classifiers.png | Practice data. Each method draws its own border between fraud (orange) and legitimate (blue).]
**Say:** All seven got the same 984 payments. They differ in how they draw the border between fraud and legitimate.
| Method | Frauds caught of 492 | False alarms of 492 | Accuracy | Average ROC-AUC |
|---|---|---|---|---|
| LR | 443 | 11 | 93.9% | 0.977 |
| LDA | 413 | 9 | 91.1% | 0.968 |
| KNN | 427 | 8 | 92.6% | 0.960 |
| CART | 452 | 38 | 92.1% | 0.921 |
| SVM | 430 | 4 | 93.3% | 0.980 |
| RF | 446 | 13 | 94.0% | 0.978 |
| GB (for XGBoost) | 450 | 15 | 94.2% | 0.981 |
**Result:** Gradient boosting and random forest came first, as in the 2019 paper. But look how close they are: LR, SVM, RF and GB differ by less than one point of ROC-AUC. These are the 2026 re-run numbers, with fraud as positive.
**Ask:** Why do these differ from Table I in the paper? || The paper counted legitimate as the positive class, and its random sample and folds were not recorded. I re-ran the same design, so the numbers are close in spirit but not identical.
**বাংলা:** সাতজনই একই ৯৮৪টা লেনদেন পেয়েছে, শুধু সীমানা টানার ধরন আলাদা। সবচেয়ে ভালো GB আর RF, তবে LR, SVM-ও খুব কাছে।

## 1. Logistic regression (LR) · লজিস্টিক রিগ্রেশন
**Say:** It gives every column a weight, adds everything up, and turns the sum into a chance from 0 to 1.
**Concept:** Positive weights push towards fraud and negative weights push away. An S-shaped curve turns any sum into a chance: a sum of 0 becomes 50%, and a sum of 2 becomes 88%. The border is a straight line.
**Example:** A guard gives points: hidden face +2, no ticket +2, known visitor -3. A high total means "stop him".
**Result:** 443 of 492 frauds with 11 false alarms. Very good for the simplest method, and its weights are easy to read.
**বাংলা:** প্রতিটা তথ্যের একটা ওজন, সব যোগ করে সম্ভাবনা। দারোয়ান নম্বর দেয়: মুখ ঢাকা +২, টিকিট নেই +২, চেনা লোক -৩। মোট বেশি হলে থামাও। ধরেছে ৪৯২-এর ৪৪৩।

## 2. Linear discriminant analysis (LDA) · এলডিএ
**Say:** It finds the centre of the fraud group and the centre of the legitimate group, then draws the straight border that separates them best.
**Concept:** It assumes that both groups are cloud-shaped and spread in the same way. It wants the two centres far apart and each group tight.
**Example:** Two teams stand in a field. You draw a line between the middle of one team and the middle of the other.
**Result:** 413 of 492 frauds, the fewest of all seven. Fraud is not one neat cloud (see Fig. 4), so the assumption does not fit well.
**বাংলা:** দুই দলের মাঝখান খুঁজে তাদের মাঝে সোজা দাগ টানে। ধরে নেয় দুই দলই গোছানো মেঘের মতো। জালিয়াতি অমন গোছানো নয়, তাই সবচেয়ে কম ধরেছে: ৪১৩।

## 3. K-nearest neighbours (KNN) · কে-নিয়ারেস্ট নেইবার
**Say:** For a new payment it looks at the 5 most similar old payments. If most of them were fraud, it says fraud.
**Concept:** Similar means a small distance between the lists of numbers. There is no real training: it remembers everything and searches when asked, so it is slow on large data.
**Example:** You move to a new street and want to know if it is safe. You ask the five nearest neighbours and go with the majority.
**Result:** 427 of 492 frauds with only 8 false alarms. Careful, but it misses more.
**বাংলা:** নতুন লেনদেনের সবচেয়ে কাছের ৫টা পুরোনো লেনদেন দেখে, বেশিরভাগ যা, সেটাই বলে। নতুন পাড়ায় গিয়ে পাঁচ প্রতিবেশীকে জিজ্ঞেস করার মতো। ধরেছে ৪২৭, ভুল সংকেত মাত্র ৮।

## 4. Decision tree (CART) · সিদ্ধান্ত গাছ
**Say:** It asks yes/no questions one after another, such as "is V14 below -2.1?", until it reaches an answer.
**Concept:** At each step it tries many questions and keeps the one that makes the two groups purest. Purity is measured by Gini, explained at Fig. 6. A tree with no limit grows until it has memorised the examples, which is called overfitting.
**Example:** The game of twenty questions: is it alive? Is it bigger than a cat?
**Result:** 452 frauds, the most of all, but 38 false alarms, also the most. Its average ROC-AUC of 0.921 is the lowest.
**Ask:** Why is one tree so weak? || It memorises small details of its training data. Change a few rows and the tree changes a lot. Random forest was invented to fix exactly this.
**বাংলা:** একটার পর একটা হ্যাঁ-না প্রশ্ন করে উত্তরে পৌঁছায়। একা একটা গাছ মুখস্থ করে ফেলে, তাই জালিয়াতি ধরেছে সবচেয়ে বেশি (৪৫২), আবার ভুল সংকেতও সবচেয়ে বেশি (৩৮)।

## 5. Support vector machine (SVM) · এসভিএম
**Say:** It draws the border that leaves the widest empty road between fraud and legitimate.
**Concept:** Only the payments nearest the road decide where it goes. They are the support vectors. With a kernel (here RBF) the road can bend.
**Example:** Two villages are fighting. You build the widest possible road between them, and only the houses at the edge matter.
**Result:** 430 frauds with only 4 false alarms, the fewest of all. It almost never accuses an honest customer.
**বাংলা:** দুই দলের মাঝে সবচেয়ে চওড়া রাস্তা বানায়। দুই গ্রামের মাঝের রাস্তা কোথায় হবে, তা ঠিক করে কিনারার বাড়িগুলো। ভুল সংকেত মাত্র ৪, সবচেয়ে কম।

## 6. Random forest (RF) · র‍্যান্ডম ফরেস্ট
**Say:** It grows 200 different trees and lets them vote.
**Concept:** Each tree sees a random part of the rows and random columns at each question, so the trees make different mistakes. When they vote, many of the mistakes cancel out. This is called bagging.
**Example:** One person guesses the weight of a cow badly. The average of 200 people is usually close.
**Result:** 446 frauds and 13 false alarms in the 2019 setup. In the real 2026 test it had the best PR-AUC, 0.81, and caught 57 of 75 frauds with 11 false alarms.
**বাংলা:** ২০০টা আলাদা গাছ ভোট দেয়। গরুর ওজন একজন আন্দাজ করলে ভুল হয়, ২০০ জনের গড় প্রায় ঠিক হয়। আসল পরীক্ষায় ৭৫-এর ৫৭টা ধরেছে, ভুল সংকেত ১১।

## 7. XGBoost and gradient boosting (GB) · এক্সজিবুস্ট ও গ্রেডিয়েন্ট বুস্টিং
**Say:** It also uses many trees, but one after another. Each new tree works on the mistakes of the trees before it. The 2019 paper used XGBoost. My 2026 re-run uses scikit-learn's gradient boosting, which works on the same idea.
**Concept:** Start with a rough guess, measure the errors, add a small tree that corrects them, and repeat. The learning rate says how big each correction is.
**Example:** You write a letter. The first teacher fixes the big errors, the next one fixes what is left, and the next one the small things.
**Result:** The best average ROC-AUC in the 2019 setup, 0.981. In the 2026 test it saved the most money, $5,488.
**Ask:** What is the difference between random forest and XGBoost? || Forest: trees grow separately and vote. Boosting: trees grow in order and each one repairs the last. Forests are harder to spoil. Boosting is often sharper but needs more tuning.
**বাংলা:** গাছগুলো একটার পর একটা আসে, প্রতিটা আগেরগুলোর ভুল ঠিক করে। চিঠি লিখলে প্রথম শিক্ষক বড় ভুল ধরেন, পরের জন বাকিটা। আসল পরীক্ষায় সবচেয়ে বেশি টাকা বাঁচিয়েছে: $৫,৪৮৮।

## How we score a model · মডেলকে নম্বর দেওয়া
**Say:** I count four boxes: frauds caught, frauds missed, false alarms, and honest payments passed. Every score comes from these four numbers.
| Score | Question it answers | Random forest, 2019 setup |
|---|---|---|
| Accuracy | How many answers were right? | (446 + 479) / 984 = 94.0% |
| Recall (sensitivity) | Of all frauds, how many were caught? | 446 / 492 = 90.7% |
| Specificity | Of all honest payments, how many passed? | 479 / 492 = 97.4% |
| Precision | Of all alerts, how many were really fraud? | 446 / 459 = 97.2% |
**Concept:** Precision and recall pull against each other. Raise more alerts and you catch more fraud, but you also annoy more honest customers.
**Example:** A fishing net. Recall: how many of the lake's fish did you catch? Precision: how much of what is in the net is fish and not old shoes?
**বাংলা:** চারটা সংখ্যা গুনি: ধরা পড়েছে, ফসকে গেছে, ভুল সংকেত, ঠিকভাবে ছেড়ে দেওয়া। মাছের জাল: রিকল মানে পুকুরের মাছের কতটা উঠল, প্রিসিশন মানে জালে যা উঠল তার কতটা মাছ আর কতটা পুরোনো জুতা।

## ROC-AUC and PR-AUC · আরওসি-এইউসি ও পিআর-এইউসি
![explained/roc.png | Six practice payments. Of the 9 fraud-legitimate pairs, 8 are in the right order, so the area is 8/9.]
**Say:** ROC-AUC says how well the model puts frauds above honest payments: 1 is perfect and 0.5 is guessing. PR-AUC looks only at the alerts, so it is stricter when fraud is rare.
**Concept:** ROC-AUC is the chance that a random fraud gets a higher score than a random honest payment. With 56,887 honest payments, even many false alarms look like a tiny share, so ROC-AUC stays high. Precision feels every false alarm.
**Example:** In the picture, one honest payment (0.7) scores above one fraud (0.6). That is one wrong pair out of nine.
**Ask:** Your random forest has the best PR-AUC but the lowest ROC-AUC. How? || It gave 6 of the 75 test frauds a score of exactly 0, so they rank level with thousands of honest payments. That hurts ROC-AUC. But at the top of the list, where the alerts are, it was the best.
**বাংলা:** ROC-AUC বলে জালিয়াতিগুলো ঠিক লেনদেনের ওপরে সাজানো হলো কি না: ১ মানে নিখুঁত, ০.৫ মানে আন্দাজ। PR-AUC শুধু সংকেতগুলো দেখে, তাই জালিয়াতি বিরল হলে এটা বেশি কড়া। ছবিতে ৯ জোড়ার ৮টা ঠিক, তাই ৮/৯।

# paper | 2019 images | ২০১৯-এর ছবি

## Fig. 1: Legitimate and fraudulent transactions · চিত্র ১: ঠিক ও জালিয়াতি লেনদেন
![paper2019/fig1_class_share.png | Fig. 1, redrawn from the same data.]
**Say:** This ring is all 284,807 payments. The blue part is honest, 99.83%. The fraud part is so thin that you can hardly see it: 492 payments, 0.17%. It shows the main problem of the project: fraud is very rare.
**Read:** The full circle is 100%. The size of each colour is its share. The fraud slice is at the top, where the thin gap is.
**Concept:** Class imbalance. When one group is tiny, accuracy stops being useful and the data must be handled with care.
**Example:** One drop of red ink in a full bucket of water. The red is there, but you will not see it unless someone points at it.
**Made by:** `fig1_share()`: counts each class with `value_counts()` and draws a ring with `ax.pie()`. The 2019 paper used a full pie.
**Ask:** Why show this picture first? || It explains every later choice: why I balanced the data, why accuracy is not enough, and why false alarms matter so much.
**Ask:** What accuracy would a model get if it always said "legitimate"? || 99.83%, and it would catch no fraud.
**বাংলা:** পুরো রিং মানে সব লেনদেন। নীলটা ঠিক, ৯৯.৮৩%। জালিয়াতির অংশ এত সরু যে প্রায় দেখাই যায় না, ০.১৭%। এক বালতি পানিতে এক ফোঁটা লাল কালির মতো। পুরো প্রকল্পের আসল সমস্যাটা এই এক ছবিতেই।

## Fig. 2: System progress · চিত্র ২: কাজের ধাপ
![paper2019/fig2_system_progress.svg | Fig. 2, the 2019 workflow, redrawn.]
**Say:** This is the road map of the 2019 system. Old payments go in at the start. They pass through feature extraction, sampling and feature modelling. Then the models are trained and tested, and each payment comes out as fraudulent or legitimate.
**Read:** Follow the arrows. Each box is one job, and the output of one box is the input of the next.
**Concept:** A machine learning pipeline. The order matters: clean first, learn next, judge last.
**Example:** A rice mill: paddy comes in, is cleaned, husked and sorted, and leaves as good rice or broken rice.
| Box | What happens there |
|---|---|
| Previous transactions | The 284,807 payments with known answers |
| Feature extraction | PCA, already done by the bank |
| Sampling methods | Explore the data, then undersample to 492 and 492 |
| Feature modelling | Scaling, removing outliers, t-SNE picture |
| Train models | The seven methods learn |
| Test the model | Check on payments kept aside |
| Classification | Fraudulent or legitimate |
**Ask:** Which box would you change today? || Sampling and testing. I would train on all the data with class weights, and test on later payments with the real share of fraud.
**বাংলা:** এটা কাজের মানচিত্র। তীর ধরে চলুন: পুরোনো লেনদেন, তথ্য বের করা, সমান করা, সাজানো, শেখানো, পরীক্ষা, শেষে ফল। চালকলের মতো: ধান ঢোকে, পরিষ্কার হয়, ভাঙে, বাছাই হয়ে চাল বের হয়।

## Fig. 3: Correlation heatmap · চিত্র ৩: সম্পর্কের রঙিন ছক
![paper2019/fig3_heatmap.png | Fig. 3, redrawn with two panels. Left: all data. Right: the balanced sample.]
**Say:** Each small square shows how strongly two columns move together. Red means they go up together, blue means one goes up while the other goes down, and white means no link. The row to look at is the last one, Class. On the left it is almost white. On the right, after balancing, strong colours appear: V14, V12 and V10 are blue, V4 and V11 are red. These columns help to find fraud.
**Read:** Pick a row and a column and look at the square where they meet. The dark red diagonal is each column compared with itself, which is always 1.
![explained/correlation.png | Practice data: what each colour means.]
**Concept:** Pearson correlation is a number from -1 to +1. With only 0.17% fraud, Class is almost always 0, so there is hardly any movement to compare and the numbers stay small. With half fraud, the difference between the groups shows.
| Column and Class | Full data | Balanced sample |
|---|---|---|
| V14 | about -0.30 | about -0.75 |
| V12 | about -0.26 | about -0.69 |
| V17 | about -0.33 | about -0.56 |
| V4 | about +0.13 | about +0.71 |
| V11 | about +0.15 | about +0.68 |
**Example:** Ice cream sales and hot days go up together: red. Umbrella sales and sunny hours go opposite ways: blue. Shoe size and exam marks: white.
**Made by:** `fig3_heatmap()`: `d.corr()` calculates every pair and `imshow()` colours it. The values in the table were read back from the colours, so they are approximate.
**Ask:** What does blue for V14 mean? || When V14 is low, fraud is more likely. Blue does not mean "bad" or "weak". Dark blue is as useful as dark red.
**Ask:** Why are V1 to V28 white against each other on the left but coloured on the right? || PCA builds columns that are unrelated over the whole data, so the left is white. The balanced sample is half fraud, and in fraud many columns shift together, so links appear.
**Ask:** Does correlation prove a cause? || No. It only says they move together. It also sees only straight-line links.
**বাংলা:** প্রতিটা ছোট ঘর বলে দুটো কলাম একসঙ্গে ওঠানামা করে কি না। লাল: একসঙ্গে বাড়ে। নীল: একটা বাড়লে আরেকটা কমে। সাদা: সম্পর্ক নেই। শেষ সারিটা দেখুন, Class। বাঁয়ে প্রায় সাদা, ডানে সমান করার পর V14, V12, V10 নীল আর V4, V11 লাল। মানে এই কলামগুলো জালিয়াতি চিনতে সাহায্য করে। গরম বাড়লে আইসক্রিম বিক্রি বাড়ে, সেটা লাল।

## Fig. 4: t-SNE · চিত্র ৪: টি-এসএনই
![paper2019/fig4_tsne.png | Fig. 4, redrawn. 984 payments from the balanced sample.]
**Say:** Every dot is one payment. Dots that are close together are payments that look alike. Most frauds, in orange, sit together on the left, and honest payments, in blue, on the right. So the two groups really are different, and a model can learn to separate them. But some orange dots are inside the blue area. Those frauds look like normal payments, and they are the hard ones.
**Read:** Look only at who is near whom. The axes have no unit and no meaning, and the distance between two far groups means little.
**Concept:** Each payment has 30 numbers, and we can't draw 30 directions. t-SNE makes a flat map that tries to keep neighbours as neighbours. Perplexity (here 30) is roughly how many neighbours each point cares about.
**Example:** A wedding hall. Nobody tells people where to stand, but families end up together. From the balcony you see the groups without knowing anyone's name.
**Made by:** `fig4_tsne()`: scale the columns, run `TSNE(n_components=2, perplexity=30)`, then draw the dots. The colours are added afterwards: t-SNE never saw the labels.
**Ask:** Did you use t-SNE to detect fraud? || No. It is only a picture to understand the data. The models used the original 30 columns.
**Ask:** What is the difference between PCA and t-SNE? || PCA turns the data and keeps the overall shape, and can be used as model input. t-SNE bends the space to keep neighbours together, and is only for looking.
**Ask:** Why are there several orange groups? || It suggests different kinds of fraud. The labels do not say which kind, so I can't prove it.
**বাংলা:** প্রতিটা ফোঁটা একটা লেনদেন। কাছাকাছি ফোঁটা মানে দেখতে একই রকম লেনদেন। কমলা (জালিয়াতি) বেশিরভাগ বাঁয়ে, নীল (ঠিক) ডানে। তাই মডেল আলাদা করতে শিখতে পারে। নীলের ভেতরে যে কয়টা কমলা, সেগুলোই কঠিন। বিয়েবাড়িতে কেউ বলে দেয় না, তবু আত্মীয়রা একসঙ্গে দাঁড়ায়, বারান্দা থেকে দেখলে দলগুলো বোঝা যায়।

## Fig. 5: Comparison of algorithms · চিত্র ৫: পদ্ধতির তুলনা
![paper2019/fig5_algorithm_comparison.png | Fig. 5, redrawn. GB stands in for the paper's XGBoost.]
**Say:** Each box is one method, tested 10 times on different parts of the data. Higher is better, and a shorter box means steadier results. SVM, random forest, logistic regression and gradient boosting are all near 0.98. Gradient boosting has the shortest box, so it is the steadiest. The single decision tree, CART, is clearly the lowest.
**Read:** The thick line is the middle score of the 10 tests. The box holds the middle half of the scores. The lines reach to the lowest and highest normal scores. Dots are unusual rounds.
![explained/boxplot.png | The parts of a box plot.]
**Concept:** One test can be lucky. Ten tests show both how good a method is and how much it changes. The height is ROC-AUC: 1 is perfect and 0.5 is guessing.
**Example:** Seven batsmen play ten matches each. You don't choose by one lucky match. You look at the usual score and at who is reliable.
**Made by:** `fig5_auc_boxplot()`: `StratifiedKFold(10)` makes the 10 parts, each with half fraud, and `cross_val_score(..., scoring="roc_auc")` gives 10 scores for each method.
**Ask:** Which method is best in this picture? || Gradient boosting by average, 0.981. But SVM (0.980), RF (0.978) and LR (0.977) overlap with it, so I would not call it a clear winner.
**Ask:** The scale starts at 0.88. Is that misleading? || It makes small differences look big. That is useful for comparing, but I should say that all methods except CART average 0.96 or more.
**Ask:** So why did the paper recommend random forest and XGBoost? || They were among the best, and they handle curved borders and mixed columns well. The 2026 real-traffic test gives a stronger reason: RF had the best PR-AUC and GB saved the most money.
**বাংলা:** প্রতিটা বাক্স একটা পদ্ধতি, ১০ বার পরীক্ষা করা। যত ওপরে তত ভালো, বাক্স যত ছোট তত স্থির। মোটা দাগটা মাঝের স্কোর। একা গাছ CART সবার নিচে। দশ ম্যাচ দেখে ব্যাটসম্যান বাছার মতো: এক ম্যাচের সেঞ্চুরি নয়, নিয়মিত কে রান করে।

## Fig. 6: Decision visualisation · চিত্র ৬: সিদ্ধান্তের গাছ
![paper2019/fig6_decision_tree.png | Fig. 6, redrawn. A small tree with two levels of questions.]
**Say:** This is a small decision tree. The first question is: is V14 at or below -2.099? If yes, go left, and 421 of those 430 payments are fraud. If no, go right, and most are legitimate. So one question on V14 already separates most of the fraud. That is why V14 is the most important column.
**Read:** Start at the top. True goes left and False goes right. In each box, "samples" is how many payments arrive, "value = [legitimate, fraud]" is how many of each kind, and "class" is the answer there.
| Path | What arrives | Answer |
|---|---|---|
| V14 low, V10 low | 5 legitimate, 421 fraud | fraud |
| V14 low, V10 high | 4 legitimate, 0 fraud | legitimate |
| V14 high, V4 low | 447 legitimate, 36 fraud | legitimate |
| V14 high, V4 high | 36 legitimate, 35 fraud | legitimate, but nearly a coin toss |
**Concept:** Gini measures how mixed a box is: 1 minus the sum of the squared shares. Half and half gives 1 - 0.25 - 0.25 = 0.5, the most mixed. A box with only one kind gives 0. The tree chooses the question that lowers Gini the most.
**Example:** A basket of red and green chillies. One good question, "is it red?", gives two clean baskets. A bad question, "is it long?", leaves both baskets mixed.
**Result:** This tiny tree is right for 908 of 984 payments, 92.3%, on the same data it learned from. It misses 71 frauds: 36 and 35 in the two right boxes.
**Made by:** `fig6_tree()`: `DecisionTreeClassifier(max_depth=2)` learns the questions and `plot_tree()` draws them.
**Ask:** Why only two levels? || To make it readable. The full CART model has many more levels. This one is for explaining.
**Ask:** What does -2.099 mean? || It is the cut-off that separated the groups best in this sample. V14 is a hidden mix, so it has no real-life unit.
**Ask:** What is wrong with the last box? || 36 and 35 is nearly a coin toss. The tree needs more questions there, which is why deeper trees and forests do better.
**বাংলা:** ওপর থেকে শুরু করুন। প্রশ্ন: V14 কি -২.০৯৯ বা তার কম? হ্যাঁ হলে বাঁয়ে, সেখানে ৪৩০টার ৪২১টাই জালিয়াতি। না হলে ডানে, বেশিরভাগ ঠিক। value মানে [ঠিক, জালিয়াতি] কতটা। Gini বলে ঘরটা কতটা মেশানো: ০.৫ মানে আধাআধি, ০ মানে একদম পরিষ্কার। লাল-সবুজ মরিচ আলাদা করার মতো: "লাল কি না" ভালো প্রশ্ন, "লম্বা কি না" খারাপ প্রশ্ন।

# new | 2026 images | ২০২৬-এর ছবি

## The 2026 pipeline · ২০২৬-এর কাজের ধাপ
![00_pipeline.svg | Each step matches one file in the repository.]
**Say:** The new road map. The big changes are three: split by time, train on all the data, and choose the alert cut-off on separate data before one final test.
**Concept:** Every choice is made before the test data is opened. If you peek at the test and then adjust, the score is no longer honest.
**Example:** You practise with old question papers, decide your plan, and open the real exam paper only once.
**বাংলা:** তিনটা বড় বদল: সময় ধরে ভাগ, সব তথ্য দিয়ে শেখানো, আর সীমা আগে ঠিক করে শেষে একবারই পরীক্ষা। আসল প্রশ্নপত্র একবারই খোলা হয়।

## Number of transactions in each class · প্রতি দলে কত লেনদেন
![01_class_imbalance.png | The same message as Fig. 1, as bars.]
**Say:** The same fact as Fig. 1 but as bars. The fraud bar is there, but too short to see: 492 against 284,315.
**Concept:** Bars compare counts, while a ring compares shares. With such a big gap, the printed numbers matter more than the drawing.
**Example:** A one-storey hut next to a tower of 578 floors.
**Made by:** `class_imbalance()` in `scripts/make_figures.py`.
**বাংলা:** চিত্র ১-এর কথাই, দণ্ড দিয়ে। ২,৮৪,৩১৫-এর পাশে ৪৯২ এত ছোট যে দেখাই যায় না, ৫৭৮ তলা দালানের পাশে এক তলা ঘরের মতো।

## Amounts of fraud and legitimate payments · জালিয়াতি ও ঠিক লেনদেনের টাকা
![02_amount_by_class.png | Share of each class by amount. The scale at the bottom is a log scale.]
**Say:** People expect fraud to be large. Here 40% of frauds are under $2, against 16% of honest payments. The tall orange peak is at about $1.
**Read:** Each line shows how that group is spread over amounts. The heights are shares of each group, not counts, so 492 frauds can be compared with 284,315 honest payments.
**Concept:** A histogram: put the amounts into bins and see how full each bin is.
**Example:** A thief with a stolen key tries it quietly on a small lock first.
**Made by:** `amount_by_class()` in `scripts/make_figures.py`.
**Ask:** Why would fraud be so small? || One common explanation is card testing: a tiny payment to see if a stolen card works. This dataset can't prove that, so I say it is a possible reason.
**বাংলা:** সবাই ভাবে জালিয়াতি মানেই বড় টাকা। কিন্তু এখানে ৪০% জালিয়াতি ২ ডলারের নিচে। চোর চুরি করা চাবি আগে ছোট তালায় চালিয়ে দেখে। এটা একটা সম্ভাব্য কারণ, প্রমাণ নয়।

## Fraud rate by hour · কোন ঘণ্টায় জালিয়াতির হার
![03_fraud_rate_by_hour.png | Share of payments that were fraud in each hour.]
**Say:** The share of fraud is highest in hours 2 to 4, up to about 1.7%, ten times the average. In those hours there are few honest payments, so fraud stands out.
**Read:** The height is a rate, frauds divided by all payments in that hour. It is not the number of frauds.
**Concept:** A rate can rise because the top number grows or because the bottom number shrinks. Here volume is at its lowest.
**Example:** Two strangers in a crowded market are nobody. The same two at 3 at night are half the people in the street.
**Made by:** `fraud_by_hour()` in `scripts/make_figures.py`.
**বাংলা:** রাত ২টা থেকে ৪টার দিকে জালিয়াতির হার সবচেয়ে বেশি, গড়ের প্রায় ১০ গুণ। তখন ঠিক লেনদেন কম, তাই হারটা বেড়ে যায়। ভিড়ের বাজারে দুই অচেনা লোক চোখে পড়ে না, রাত তিনটায় পড়ে। ঘণ্টাটা আনুমানিক।

## Balanced test against real traffic · সমান পরীক্ষা আর আসল লেনদেন
![05_balanced_vs_real.png | The most important picture of the 2026 work.]
**Say:** This is the main finding. Blue is precision on the balanced test, as in 2019: about 97%. Orange is the same kind of model on real traffic: 3.8% for logistic regression and 7.8% for random forest. The model did not break. The world around it changed: real life has far more honest payments, so even a small error rate makes many false alarms.
**Concept:** The base rate. Precision depends on how common fraud is, not only on how good the model is.
| Random forest, trained on balanced data | Balanced test | Real traffic |
|---|---|---|
| Honest payments tested | 492 | 56,887 |
| Wrongly flagged | 13 (2.6%) | 760 (1.3%) |
| Frauds caught | 446 | 64 |
| Precision | 446 / 459 = 97.2% | 64 / 824 = 7.8% |
**Example:** A smoke alarm goes wrong on 1 day in 100. In a house with a fire every second day, almost every alarm is real. In a house with one fire in two years, most alarms are false. Same alarm, different house.
**Made by:** `part_a()` and `part_c()` in `scripts/run_experiments.py` give the numbers, and `balanced_vs_real()` draws them.
**Ask:** Was your 2019 paper wrong? || The calculation answered an easier question. It compared methods on balanced data. It did not show how many false alarms a bank would get. In 2026 I measured that and fixed the test.
**Ask:** How did you fix it? || Train on all the data, split by time, and choose the cut-off on separate data. Precision went from 7.8% to 84%, and recall from 85% to 76%.
**বাংলা:** ২০২৬-এর সবচেয়ে জরুরি ছবি। সমান তথ্যে প্রিসিশন ৯৭%, আসল লেনদেনে ৭.৮%। মডেল নষ্ট হয়নি, চারপাশটা বদলেছে। ধোঁয়ার অ্যালার্ম একই, কিন্তু যে বাড়িতে আগুন প্রায় লাগেই না, সেখানে বেশিরভাগ অ্যালার্মই মিথ্যা। ১.৩% ভুলও ৫৬,৮৮৭ জনের মধ্যে ৭৬০টা মিথ্যা সংকেত।

## Precision-recall curve · প্রিসিশন-রিকল রেখা
![04_precision_recall.png | Each line is one model on the last 7.7 hours.]
**Say:** Moving right means catching more fraud. Height means how many alerts are correct. A good line stays high for as long as possible. All three stay near the top until about 65 to 75% of frauds are caught, then fall steeply. The last frauds are very expensive to catch.
**Read:** Each point is one possible cut-off. The dashed line at the bottom is guessing: 0.13%.
**Concept:** PR-AUC is roughly the area under this line: 0.81 for random forest, 0.78 for gradient boosting, 0.77 for logistic regression.
**Example:** Picking mangoes. The low ones are quick and good. For the last few at the top you break branches and bring down many leaves.
**Ask:** Is random forest clearly the best? || No. The test has only 75 frauds, and the 95% ranges overlap: 0.74 to 0.90 for RF, 0.70 to 0.87 for GB.
**বাংলা:** ডানে গেলে বেশি জালিয়াতি ধরা, ওপরে মানে সংকেত ঠিক। রেখা যত দূর উঁচু থাকে তত ভালো। আম পাড়ার মতো: নিচেরগুলো সহজ, একদম ওপরের কয়টা পাড়তে ডাল ভাঙে।

## Confusion matrix · কনফিউশন ম্যাট্রিক্স
![06_confusion_matrix.png | Random forest decisions in the test period.]
**Say:** In the final test there were 75 frauds. The model caught 57 and missed 18. Among 56,887 honest payments it stopped only 11 by mistake.
**Read:** Rows are the truth and columns are the model's answer. Top left and bottom right are correct answers.
**Concept:** Precision is 57 / (57 + 11) = 84%. Recall is 57 / 75 = 76%. An analyst checks 68 alerts, and about 5 of every 6 are real.
**Example:** A gatekeeper in one evening: 57 thieves caught, 18 slipped in, 11 guests insulted, and everybody else walked in happily.
**Made by:** `at_threshold()` in `src/fraud/metrics.py` counts the boxes.
**বাংলা:** শেষ পরীক্ষায় ৭৫টা জালিয়াতির ৫৭টা ধরা, ১৮টা ফসকেছে। ৫৬,৮৮৭ ভালো লেনদেনের মাত্র ১১টায় ভুল সংকেত। দারোয়ান ৫৭ চোর ধরেছে, ১৮ জন ঢুকে গেছে, ১১ অতিথি অপমানিত।

## Savings against number of alerts · টাকা বাঁচানো আর সংকেতের সংখ্যা
![07_savings_vs_alerts.png | Net savings as more alerts are checked. Dots mark the chosen cut-offs.]
**Say:** Each alert costs an analyst's time, which I assumed to be $5. At first every alert finds fraud, so the line climbs. Later the alerts are mostly false, so each one only costs $5 and the line goes down. The best point is near the top.
**Concept:** Net savings = fraud money caught - $5 x number of alerts. The dots are not exactly on the peaks, because the cut-off was chosen on earlier data, as in real life.
**Example:** Digging for potatoes. The first rows fill your basket. After a while you are only digging soil and paying the worker.
| Model | Alerts | Fraud money caught | Review cost | Net savings |
|---|---|---|---|---|
| Logistic regression | 65 | $4,763 | $325 | $4,438 |
| Random forest | 68 | $5,091 | $340 | $4,751 |
| Gradient boosting | 94 | $5,958 | $470 | $5,488 |
**Ask:** Why does gradient boosting win here but not on PR-AUC? || It caught one more fraud than random forest, 58 against 57, and the ones it caught were worth more. PR-AUC counts frauds. This picture counts money.
**Ask:** Is $5 a real cost? || No, it is my assumption to show the method. A bank would put in its own number, and the best cut-off would move.
**বাংলা:** প্রতিটা সংকেত দেখতে খরচ ধরা হয়েছে ৫ ডলার। শুরুতে টাকা বাঁচে, পরে শুধু খরচ বাড়ে। আলু তোলার মতো: প্রথম সারিতে ঝুড়ি ভরে, পরে শুধু মাটি খোঁড়া আর মজুরি। সবচেয়ে বেশি বাঁচিয়েছে GB।

## Feature importance · কোন তথ্য বেশি কাজে লেগেছে
![08_feature_importance.png | The ten most useful columns for the random forest.]
**Say:** I shuffled one column at a time and measured how much worse the model became. V14 hurt the most, then V4, then the amount. So the model relies on these most.
**Concept:** Permutation importance. Shuffling a column destroys its information and leaves the rest. If the score drops, the column was needed. If nothing happens, it was not.
**Example:** Take one spice out of the curry. If everyone notices, it was important. If nobody does, it was not.
**Made by:** `permutation_importance()` in `scripts/run_experiments.py`, repeated 5 times on the tuning data.
**Ask:** Does this agree with 2019? || Yes on the main point: V14 is the first question in Fig. 6 and among the strongest colours in Fig. 3. Three different methods point to it.
**Ask:** Why are most values so small? || Many columns carry similar signals. When one is shuffled, the others cover for it. And with only 33 frauds in the tuning data, the small values are uncertain.
**বাংলা:** একেকটা কলাম এলোমেলো করে দেখা, মডেল কতটা খারাপ হয়। V14 এলোমেলো করলে সবচেয়ে ক্ষতি। তরকারি থেকে একটা মসলা বাদ দিন: সবাই টের পেলে সেটা জরুরি ছিল।

# code | Functions | ফাংশন

## load() · তথ্য পড়া
**Say:** It reads the file and adds my two new columns, log_amount and hour.
**Example:** Goes in: Time 90,000 and Amount 88.35. Comes out, added: hour 1.0 and log_amount 4.49.
```python
import numpy as np

print("log_amount:", round(float(np.log1p(88.35)), 2))
print("hour:", (90_000 % 86_400) / 3_600)
```
**বাংলা:** ফাইল পড়ে আর দুটো নতুন কলাম যোগ করে: টাকার লগ আর ঘণ্টা।

## balanced_undersample() · দুই দল সমান করা
**Say:** It keeps every fraud, picks the same number of honest payments at random, and mixes them. The seed 42 makes the random pick the same every time.
**Example:** 10 payments with 3 frauds become 6 payments, 3 and 3.
```python
import pandas as pd
from fraud import data

table = pd.DataFrame({"Time": range(10), "Class": [0, 0, 0, 1, 0, 0, 1, 0, 0, 1]})
small = data.balanced_undersample(table)
print("before:", len(table), " after:", len(small), " frauds:", int(small["Class"].sum()))
```
**বাংলা:** সব জালিয়াতি রাখে, সমান সংখ্যক ঠিক লেনদেন লটারি করে নেয়। ১০টা থেকে হলো ৬টা: ৩ আর ৩।

## time_split() · সময় ধরে ভাগ
**Say:** It sorts the payments by time and cuts them: the first 70% to learn, the next 10% to choose the cut-off, and the last 20% to test.
**Example:** 284,807 payments become 199,364, 28,481 and 56,962. No payment in the test is earlier than one in training.
**Ask:** Why not shuffle first? || Shuffling lets the model learn from tomorrow to predict yesterday. A bank never can.
**বাংলা:** সময় অনুযায়ী সাজিয়ে তিন ভাগ: প্রথম ৭০% শেখা, পরের ১০% সীমা ঠিক করা, শেষ ২০% পরীক্ষা।

## xy() · প্রশ্ন আর উত্তর আলাদা করা
**Say:** It splits the table in two: X is the 30 numbers the model may see, and y is the answer.
**Example:** X is the question paper and y is the answer sheet. The student must not see y during the test.
**বাংলা:** X হলো প্রশ্ন, মানে ৩০টা সংখ্যা। y হলো উত্তর, ০ বা ১।

## paper_2019_models() and full_data_models() · মডেল বানানো
**Say:** The first returns the seven methods of 2019. The second returns the three models of 2026, which learn from all the data.
| Setting | Meaning | Why |
|---|---|---|
| `n_estimators=200` | 200 trees | More votes, steadier answer |
| `class_weight="balanced"` | A mistake on a fraud costs more | Stops the model ignoring fraud |
| `min_samples_leaf=2` | At least 2 payments in each last box | Less memorising |
| `learning_rate=0.05` | Small corrections in boosting | Slow but careful learning |
| `early_stopping=True` | Stop when it no longer improves | Less memorising |
| `random_state=42` | Fixed randomness | The same result every time |
**Example:** Class weight is a teacher who says: a mistake on question 7 costs ten marks, so nobody skips it.
**বাংলা:** প্রথমটা ২০১৯-এর সাত পদ্ধতি দেয়, দ্বিতীয়টা ২০২৬-এর তিনটা। class_weight মানে জালিয়াতি ভুল করলে শাস্তি বেশি, যেমন এক প্রশ্নে ভুল করলে দশ নম্বর কাটা।

## net_savings() · কত টাকা বাঁচল
**Say:** Money of the frauds we caught, minus $5 for every alert.
**Example:** We raise 3 alerts. Two are real frauds of $200 and $40, and one is a false alarm. Savings: 240 - 15 = $225.
```python
import numpy as np
from fraud import metrics

fraud = np.array([1, 1, 0, 0])
amount = np.array([200.0, 40.0, 60.0, 10.0])
alert = np.array([True, True, True, False])
print(metrics.net_savings(fraud, alert, amount))
```
**বাংলা:** ধরা পড়া জালিয়াতির টাকা, তা থেকে প্রতি সংকেতে ৫ ডলার বাদ। ২৪০ - ১৫ = ২২৫।

## best_threshold() · সবচেয়ে ভালো সীমা
**Say:** The model gives a score, not a yes or no. This function tries 400 cut-offs among the most suspicious 10% and keeps the one that saves the most money on the tuning data.
**Example:** How hot must it be before you switch on the fan? You try a few settings in one week and keep the best one for the next.
**Ask:** Why not just use 0.5? || The score is not a true chance here. The chosen cut-offs were 0.18 for RF, 0.02 for GB and 0.99996 for LR. At 0.5, LR would raise 2,678 alerts to catch 69 frauds.
**বাংলা:** মডেল দেয় নম্বর, হ্যাঁ-না নয়। কোন নম্বরের ওপরে সংকেত দেব? ৪০০টা সীমা চালিয়ে যেটায় সবচেয়ে বেশি টাকা বাঁচে, সেটা রাখা হয়।

## at_threshold() · চার ঘর গোনা
**Say:** With the cut-off fixed, it counts the four boxes and works out precision, recall and the rest.
```python
import numpy as np
from fraud import metrics

fraud = np.array([1, 1, 1, 0, 0, 0, 0, 0])
score = np.array([0.9, 0.7, 0.2, 0.8, 0.3, 0.1, 0.1, 0.0])
r = metrics.at_threshold(fraud, score, np.full(8, 50.0), 0.5)
print("caught", r["tp"], " missed", r["fn"], " false alarms", r["fp"])
print("precision", round(r["precision"], 2), " recall", round(r["recall"], 2))
```
**বাংলা:** সীমা ঠিক হলে চারটা ঘর গোনে: ধরা, ফসকানো, ভুল সংকেত, ঠিকভাবে ছাড়া।

## recall_at_fpr() · নির্দিষ্ট ভুলের মধ্যে কত ধরা
**Say:** Suppose the bank allows false alarms on only 1 in 1,000 honest customers. How much fraud can we still catch? Here: 80% for LR and RF, and 79% for GB.
**Example:** The guard may wrongly stop only one guest in a thousand. How many thieves can he still catch?
**বাংলা:** হাজারে মাত্র একজন ভালো গ্রাহককে বিরক্ত করা যাবে, এই শর্তে কত জালিয়াতি ধরা যায়? প্রায় ৮০%।

## bootstrap_ci() · কতটা নিশ্চিত
**Say:** It makes 200 new test sets by drawing payments with repetition, scores each one, and reports the middle 95% of the scores. For random forest: 0.74 to 0.90.
**Concept:** With only 75 frauds, luck matters. The range shows how much the score could move with other payments.
**Example:** Taste one spoon of soup and guess the salt. Stir and taste 200 spoons, and you know how much your guess moves.
**বাংলা:** ২০০ বার নতুন করে লেনদেন তুলে স্কোর মাপা, তারপর মাঝের ৯৫% বলা। জালিয়াতি মাত্র ৭৫টা, তাই ভাগ্যের প্রভাব থাকে। সীমা: ০.৭৪ থেকে ০.৯০।

## part_a(), part_b(), part_c() · তিনটা পরীক্ষা
| Function | What it does | What it showed |
|---|---|---|
| `part_a()` | Repeats 2019: balanced data, 10 folds, seven methods | Every method reaches 92 to 99% precision |
| `part_b()` | 2026: all data, time split, three models | RF catches 57 of 75 with 11 false alarms |
| `part_c()` | Trains the 2019 way, tests on real traffic | RF precision falls to 7.8% |
**Say:** Part A repeats the old study, part C shows its weakness, and part B is the better way.
**বাংলা:** part_a পুরোনো গবেষণা আবার করে, part_c তার দুর্বলতা দেখায়, part_b ভালো উপায়টা দেখায়।

# hard | Hard questions | কঠিন প্রশ্ন

## Questions about the 2019 paper · ২০১৯-এর পেপার নিয়ে প্রশ্ন
**Ask:** Are these the original 2019 images? || They are redrawn in 2026 from the same public data and the recipe in the paper. The original code was not kept. Fig. 1 is now a ring, and Fig. 3 has two panels to make the point clearer.
**Ask:** What was new in your paper? || It compared seven methods on the same data under the same conditions, and argued which ones suit a bank. It is a comparison study, not a new algorithm.
**Ask:** What was the biggest weakness? || Testing on balanced data. It hides the false alarms of real life. Also, the confusion matrix used legitimate as the positive class, which makes precision look high.
**Ask:** CART has an accuracy of 0.586 in Table I. Is that right? || It does not fit the other CART numbers in the same table. With sensitivity 0.885 and specificity 0.91 it should be near 0.9. My re-run gives 0.921. I say this openly.
**বাংলা:** ছবিগুলো ২০২৬ সালে একই তথ্য ও একই নিয়মে আবার আঁকা; পুরোনো কোড রাখা ছিল না। পেপারের সবচেয়ে বড় দুর্বলতা: সমান তথ্যে পরীক্ষা, যা আসল জীবনের ভুল সংকেত লুকিয়ে রাখে।

## Questions about choices · কেন এভাবে করলেন
**Ask:** Why not deep learning? || There are only 492 frauds and the data is already a table of numbers. Tree methods usually do well on such tables, train fast and are easier to explain.
**Ask:** Why is accuracy not in your 2026 results? || With 0.13% fraud in the test, a model that does nothing is 99.87% accurate. The number says nothing.
**Ask:** Which model would you give to a bank? || It depends on the goal. If analysts have little time, random forest: 68 alerts and 84% precision. If saving money matters most, gradient boosting: $5,488. I would test on more data first.
**Ask:** What about fraud that changes over time? || That is called concept drift. Two days of data can't show it. In real use I would watch the scores and retrain regularly.
**Ask:** What would you do next? || Use real review costs, a longer period, and send alerts into an automated case workflow. That connects to my work in finance automation.
**বাংলা:** ডিপ লার্নিং নয় কেন? জালিয়াতি মাত্র ৪৯২টা, আর তথ্য আগেই টেবিলে সাজানো। কোন মডেল দেব? সময় কম থাকলে র‍্যান্ডম ফরেস্ট, টাকা বাঁচানো আসল হলে গ্রেডিয়েন্ট বুস্টিং।

## How to answer "what do you mean by this image?" · "এই ছবির মানে কী?" কীভাবে উত্তর দেবেন
| Step | Say | Example for Fig. 4 |
|---|---|---|
| 1 | What it shows | Every dot is one payment |
| 2 | How to read it | Close dots are similar payments |
| 3 | What we see | Fraud and honest payments form separate groups, with some overlap |
| 4 | Why it matters | So a model can learn it, but some frauds will be hard |
**Say:** Four short sentences: what it shows, how to read it, what we see, why it matters. Then stop and let them ask.
**বাংলা:** চারটা ছোট বাক্য: ছবিতে কী আছে, কীভাবে পড়তে হয়, কী দেখা যাচ্ছে, কেন জরুরি। তারপর থামুন।
