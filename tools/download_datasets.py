"""Dataset download guide for KT Fairness experiments.

This project uses 3 datasets. Due to their size, they are not included
in the repository. Follow the instructions below to download and prepare them.

All datasets should be placed under Datasets/ at the project root.
"""

DATASETS = {
    "ASSIST2009": {
        "description": "ASSISTments 2009-2010 skill builder dataset",
        "source": "https://sites.google.com/site/assistmentsdata/",
        "size": "~179MB (processed)",
        "students": "~4,000",
        "notes": "Download the 'skill_builder_data.csv' and process into 6-line format.",
    },
    "EdNet": {
        "description": "EdNet KT1 dataset by Riiid",
        "source": "https://github.com/riiid/ednet",
        "size": "~47MB (processed)",
        "students": "~5,000",
        "notes": "Download KT1 subset. Process into 6-line format.",
    },
    "junyi": {
        "description": "Junyi Academy math tutoring dataset",
        "source": "https://github.com/junyiacademy/junyi-dataset",
        "size": "~670MB (processed train_test only)",
        "students": "~191,000",
        "notes": "Download junyi_ProblemLog_for_PSLC.txt. The raw file is ~9GB but only the processed train_test/ files are needed.",
    },
}

EXPECTED_STRUCTURE = """Datasets/
├── ASSIST2009/
│   ├── train_test/
│   │   ├── train_all_feature.txt
│   │   └── test_all_feature.txt
│   ├── graph/
│   │   ├── ques_skill.csv
│   │   └── ques_hierarchy.csv
│   └── encode/
│       ├── question_id_dict.txt
│       └── skill_id_dict.txt
├── EdNet/
│   ├── train_test/
│   ├── graph/
│   └── encode/
└── junyi/
    ├── train_test/
    └── graph/
"""


def main():
    print("=" * 60)
    print("KT Fairness - Dataset Download Guide")
    print("=" * 60)

    for name, info in DATASETS.items():
        print(f"\n{name}:")
        print(f"  Description: {info['description']}")
        print(f"  Source: {info['source']}")
        print(f"  Size: {info['size']}")
        print(f"  Students: {info['students']}")
        print(f"  Notes: {info['notes']}")

    print(f"\nExpected directory structure:")
    print(EXPECTED_STRUCTURE)

    # Check what's already present
    import os
    base = os.path.join(os.path.dirname(__file__), "..", "Datasets")
    if os.path.exists(base):
        print("Currently present:")
        for name in DATASETS:
            path = os.path.join(base, name)
            if os.path.exists(path):
                print(f"  [OK] {name}")
            else:
                print(f"  [MISSING] {name}")
    else:
        print(f"\nDatasets/ directory not found at {base}")


if __name__ == "__main__":
    main()
