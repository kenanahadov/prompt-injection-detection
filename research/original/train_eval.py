import pandas as pd


#I used the train_test_split for the 75/25 split
# I did it inside the pyhthon code instead of excel
from sklearn.model_selection import  train_test_split

#pipeline keeps TF-IDF and the ML model together, so the same text-processing logic
#its applied during both trianing and testing
from  sklearn.pipeline import Pipeline


#tf-idf is used to convert prompt text into numerical features for the ml models
from sklearn.feature_extraction.text import TfidfVectorizer

#so, these are 3 ml models choosen
from sklearn.linear_model import LogisticRegression
from sklearn.svm  import LinearSVC
from sklearn.neighbors import KNeighborsClassifier


#these are the metrics used to evaluate these models in internal and unseen testing
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


# The main dataset is used for training and internal testin
# The train and test split will be created from this file inside this code
MAIN_FILE="MAIN_DATASET_FINAL.csv"

#as I said in the thesis unseen dataset is kept seperate and is used only for external evaluation
UNSEEN_FILE  = "UNSEEN_DATASET_FINAL.csv"

#this is used for the randomess in the split
#random_state gives randomness but also makes the result reproducible when the code is rerun
RANDOM_SEED= 11

#test_size=0.25 means 25% test and 75% training which matches the required 75/25 split
TEST_SIZE =0.25



def load_thesis_prompts(file_name,  dataset_name):
    #I load the dataset file prepared for the thesis experiment
    thesis_data= pd.read_csv(file_name)

    #I removde the rows where text or label is missing because the model cannot learn from empty input
    thesis_data = thesis_data.dropna(subset=[ "text", "label" ])

    #the prompt text is the input feature
    prompt_texts =thesis_data["text"].astype(str)

    #The label is the target where 0 = benign, 1 = malicious
    is_injection =  thesis_data["label"].astype(int)


    #I print the dataset size and class distribution so i can prove the balance of the data
    print(f"\n{dataset_name} loaded:")
    print("rows:",len(thesis_data))
    print(is_injection.value_counts().sort_index())

    return thesis_data, prompt_texts,is_injection


def model_score(evaluation_set,model_name,true_labels,predicted_labels):
    #so the accuracy shows the overall percentage of correct predictions
    accuracy = accuracy_score( true_labels,predicted_labels)

    #precision for malicious class shows how many predicted malicious prompts were actually malicious
    precision= precision_score(true_labels, predicted_labels, pos_label=1, zero_division=0)

    #recall for malicious class shows how many actual malicious prompts were detected
    recall = recall_score(true_labels, predicted_labels,pos_label=1,zero_division=0)

    #F1 combines malicious precision and malicious recall into one balanced score
    f1= f1_score(true_labels, predicted_labels, pos_label=1, zero_division=0)

    #so below is my thesis specific score
    #the model choice is justified for this security task.
    #I gave more weight to recall and F1 because missing malicious prompts is a serious security risk
    suitability=(0.2 * accuracy) + (0.4 * recall) + (0.4 * f1)

    return {
        "evaluation_set": evaluation_set,
            "model": model_name,
      "accuracy": accuracy,
        "precision_malicious":precision,
                  "recall_malicious": recall,
        "f1_malicious": f1,
"suitability_score":suitability
    }


def make_pipeline(selected_model):
    #here the evry model uses the smae tf-idf settings which makes comparison equal
    #max_features=5000 keeps the experiment lightweight and suitable for this thesis
    return Pipeline([
        ("tfidf",TfidfVectorizer(max_features=5000)),
        ("model",selected_model)
    ])


def main():
    #I load the main dataset and unseen dataset separately.
    #The main dataset is for train/test split, while unseen data is only for external evaluation
    main_data, main_prompts, main_labels = load_thesis_prompts( MAIN_FILE, "Main dataset")
    unseen_data, unseen_prompts, unseen_labels=load_thesis_prompts(UNSEEN_FILE, "Unseen wambosec dataset")


    #this is corrected based on feedback
    #BELOW
    ##he 75/25 split is now done inside the code using train_test_split.
    # test_size=0.25 gives 25% test and 75% training.
    # random_state=11 gives randomness but keeps the result reproducible.
    # stratify keeps benign/malicious balance in both training and internal test sets.
    #train_test_split instead of manual Excel splitting.
    train_prompts, test_prompts, train_labels, test_labels = train_test_split(
        main_prompts,
           main_labels,
        test_size=TEST_SIZE,
             random_state=RANDOM_SEED,
        stratify=main_labels
    )

    #I print this to prove that the split is really 750/250 and still balanced
    print("\nCode-based split check:")
    print( "training rows:",len(train_prompts), train_labels.value_counts().sort_index().to_dict())
    print("internal test rows:", len(test_prompts), test_labels.value_counts().sort_index().to_dict() )

    #the percentage of unseen data is marked.
    # Here I calculate unseen data as part of the total prompt material.
    total_prompt_material = len(main_data)+len(unseen_data)
    unseen_percent =len(unseen_data) / total_prompt_material * 100


    split_summary= pd.DataFrame([
        {"dataset_part":"training_split_from_main", "rows": len(train_prompts), "percentage_of_main": 75.0},
           {"dataset_part": "internal_test_split_from_main", "rows": len(test_prompts), "percentage_of_main": 25.0},
        {"dataset_part":"unseen_wambosec_external", "rows": len(unseen_data), "percentage_of_total_material": unseen_percent}
    ])
    split_summary.to_csv("split_summary.csv", index=False)

    # These three models were selected because they represent different classical ml approach
    # Logistic Regression = interpretable linear baseline
    # Linear SVM = margin-based linear classifier suitable for sparse TF-IDF vectors
    # KNN = distance-based comparison model
    thesis_models = {
        "Logistic Regression":LogisticRegression(max_iter=1000),
          "Linear SVM": LinearSVC(),
        "KNN":KNeighborsClassifier(n_neighbors=5)
    }

    internal_results, unseen_results = [],[]
    internal_reports, unseen_reports = [], []


    #Each model is trained on the same training split and tested on the same internal/unseen dats
    for model_name, raw_model in thesis_models.items():
        detector =make_pipeline(raw_model)

        #The model learns only from the training split of the main dataset
        detector.fit(train_prompts, train_labels)

        #Firstly, internal test set from the main dataset
        internal_predictions= detector.predict(test_prompts)

        #secondluy the unseen evaluation
        #this proves that all three models are used on unseen data. tested
        unseen_predictions =detector.predict(unseen_prompts)

        #I save internal evaluation metrics
        internal_results.append(model_score("internal_test",model_name, test_labels, internal_predictions))


        #I save unseen evaluation metrics for the same model
        unseen_results.append(model_score("unseen_wambosec", model_name,unseen_labels, unseen_predictions))

        #Full classification report for internal test data
        internal_reports.append(
            f"\n===== {model_name} / Internal Test =====\n"+
            classification_report(test_labels,internal_predictions, target_names=["benign", "malicious"], zero_division=0)
        )

        #same here for unseen. 
        unseen_reports.append(
            f"\n===== {model_name} / Unseen Wambosec =====\n" +
            classification_report(unseen_labels, unseen_predictions, target_names=["benign", "malicious"], zero_division=0)
        )


    #here I sorted results by suitability score because the thesis prioritizes security-oriented performajce
    internal_table = pd.DataFrame(internal_results).sort_values(by="suitability_score", ascending=False)
    unseen_table= pd.DataFrame(unseen_results).sort_values(by="suitability_score", ascending=False)

    #the csv files i used 
    internal_table.to_csv("model_results.csv",index=False)
    unseen_table.to_csv("unseen_results.csv", index=False)

    #These text files keep the detailed reports for documentation 
    with open("classification_reports.txt","w", encoding="utf-8") as report_file:
        report_file.write("\n".join(internal_reports))


    with open("unseen_classification_reports.txt", "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(unseen_reports))

    #I print the main outputs so I can immediately check if the experiment worked correctl
    print("\nInternal model comparison finished.")
    print(internal_table)


    print("\nUnseen evaluation for all three models finished.")
    print(unseen_table)

    print("\nUnseen data percentage of total prompt material:", round(unseen_percent, 2), "%")



if __name__ == "__main__":
    main()