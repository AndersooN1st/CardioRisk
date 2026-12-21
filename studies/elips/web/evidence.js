const EVIDENCE = {
  "mi": {
    "rate": 0.02711323764,
    "loss": [
      0.1238298888,
      0.1237987525,
      0.1239347519
    ],
    "deltas": [
      [
        -3.113626265e-05,
        -0.0001141129088,
        4.947739283e-05
      ],
      [
        0.0001048630744,
        -0.000196042507,
        0.0003586613765
      ],
      [
        0.000135999337,
        -0.0001725795004,
        0.000397959322
      ]
    ]
  },
  "stroke": {
    "rate": 0.006379585327,
    "loss": [
      0.03908141384,
      0.03882554859,
      0.03885597353
    ],
    "deltas": [
      [
        -0.0002558652502,
        -0.0004632361531,
        -3.201127176e-05
      ],
      [
        -0.000225440313,
        -0.000432676008,
        3.832075413e-06
      ],
      [
        3.042493719e-05,
        -5.537288114e-05,
        9.611294165e-05
      ]
    ]
  },
  "experiment": {
    "early": {
      "n": 1185,
      "events": {
        "mi": 31,
        "stroke": 11
      },
      "fasting": 1009,
      "random": 8,
      "early_contact": 349,
      "through_330_among_early": 344,
      "prior_stroke": 30,
      "stroke_after_prior": 0
    },
    "late": {
      "n": 1254,
      "events": {
        "mi": 34,
        "stroke": 8
      },
      "fasting": 942,
      "random": 142,
      "early_contact": 355,
      "through_330_among_early": 353,
      "prior_stroke": 26,
      "stroke_after_prior": 0
    },
    "primary_C": 0.01,
    "pairs": [
      {
        "endpoint": "mi",
        "C": 0.001,
        "analysis": "post_hoc",
        "without": 0.12442093378755827,
        "with_glucose": 0.1244352395432456,
        "delta": 1.4305755687338273e-05
      },
      {
        "endpoint": "mi",
        "C": 0.01,
        "analysis": "primary",
        "without": 0.1237987525313554,
        "with_glucose": 0.12393475186838611,
        "delta": 0.00013599933703070666
      },
      {
        "endpoint": "mi",
        "C": 0.1,
        "analysis": "post_hoc",
        "without": 0.12389945939700042,
        "with_glucose": 0.12422821353997535,
        "delta": 0.0003287541429749241
      },
      {
        "endpoint": "stroke",
        "C": 0.001,
        "analysis": "post_hoc",
        "without": 0.03907108258478449,
        "with_glucose": 0.03907388131827634,
        "delta": 2.7987334918488926e-06
      },
      {
        "endpoint": "stroke",
        "C": 0.01,
        "analysis": "primary",
        "without": 0.03882554858809394,
        "with_glucose": 0.03885597352528233,
        "delta": 3.0424937188383572e-05
      },
      {
        "endpoint": "stroke",
        "C": 0.1,
        "analysis": "post_hoc",
        "without": 0.04030439785652448,
        "with_glucose": 0.04038604873494503,
        "delta": 8.165087842054719e-05
      }
    ],
    "sites": [
      {
        "site": 1,
        "early": {
          "n": 271,
          "fasting": 228
        },
        "late": {
          "n": 387,
          "fasting": 322
        },
        "omitted": {
          "mi": 0.0002025602833,
          "stroke": 8.517523867e-05
        }
      },
      {
        "site": 2,
        "early": {
          "n": 391,
          "fasting": 343
        },
        "late": {
          "n": 332,
          "fasting": 214
        },
        "omitted": {
          "mi": 9.396644029e-05,
          "stroke": 1.138170245e-05
        }
      },
      {
        "site": 3,
        "early": {
          "n": 380,
          "fasting": 297
        },
        "late": {
          "n": 349,
          "fasting": 245
        },
        "omitted": {
          "mi": 2.067126636e-05,
          "stroke": 3.273256215e-07
        }
      },
      {
        "site": 4,
        "early": {
          "n": 143,
          "fasting": 141
        },
        "late": {
          "n": 186,
          "fasting": 161
        },
        "omitted": {
          "mi": 0.0002159786388,
          "stroke": 2.792277381e-05
        }
      }
    ],
    "outcomes": {
      "mi": {
        "delta_interval": [
          -0.0001725795004,
          0.000397959322
        ],
        "selected": "LR-0.001",
        "cv_winner": "Prior",
        "fold_events": [
          6,
          6,
          6,
          6,
          7
        ],
        "models": {
          "Prior": {
            "cv_auc": 0.5,
            "test_auc": 0.5,
            "cv_loss": 0.1211624468,
            "test_loss": 0.1245772478
          },
          "AgeSex": {
            "cv_auc": 0.4164270029,
            "test_auc": 0.6729628737,
            "cv_loss": 0.1213863096,
            "test_loss": 0.1242750061
          },
          "LR-0.001": {
            "cv_auc": 0.448801054,
            "test_auc": 0.612246866,
            "cv_loss": 0.1212605605,
            "test_loss": 0.1244352395
          },
          "Forest": {
            "cv_auc": 0.4616563147,
            "test_auc": 0.5526880424,
            "cv_loss": 0.1238084236,
            "test_loss": 0.124311712
          }
        },
        "auc_interval": [
          0.5096630906,
          0.7189036885
        ],
        "sensitivity": {
          "fasting": {
            "n": 942,
            "events": 26,
            "without": 0.1259209606,
            "with_glucose": 0.126087569
          },
          "both_labs": {
            "n": 858,
            "events": 20,
            "without": 0.1106463174,
            "with_glucose": 0.1108656469
          },
          "all_features": {
            "n": 850,
            "events": 20,
            "without": 0.111456933,
            "with_glucose": 0.1116796249
          },
          "day330": {
            "n": 1252,
            "events": 34,
            "without": 0.123958057,
            "with_glucose": 0.1240951353
          },
          "complete365": {
            "n": 899,
            "events": 24,
            "without": 0.1226154354,
            "with_glucose": 0.1227529943
          }
        },
        "tertiles": [
          {
            "n": 418,
            "events": 8,
            "predicted": 0.0257344661,
            "observed": 0.01913875598
          },
          {
            "n": 418,
            "events": 8,
            "predicted": 0.02589986985,
            "observed": 0.01913875598
          },
          {
            "n": 418,
            "events": 18,
            "predicted": 0.02667379862,
            "observed": 0.04306220096
          }
        ],
        "auc_minus_one": [
          0.6014406358668654,
          0.6305265772478886
        ],
        "p05_p95": [
          0.025666585662252172,
          0.027061559681452137
        ]
      },
      "stroke": {
        "delta_interval": [
          -5.537288114e-05,
          9.611294165e-05
        ],
        "selected": "LR-0.1",
        "cv_winner": "LR-0.1",
        "fold_events": [
          2,
          2,
          2,
          2,
          3
        ],
        "models": {
          "Prior": {
            "cv_auc": 0.5,
            "test_auc": 0.5,
            "cv_loss": 0.05276921744,
            "test_loss": 0.03912048207
          },
          "AgeSex": {
            "cv_auc": 0.6937843244,
            "test_auc": 0.4562600321,
            "cv_loss": 0.05239729863,
            "test_loss": 0.03914664363
          },
          "LR-0.1": {
            "cv_auc": 0.7950548585,
            "test_auc": 0.5108346709,
            "cv_loss": 0.04734765477,
            "test_loss": 0.04038604873
          },
          "Forest": {
            "cv_auc": 0.779496272,
            "test_auc": 0.6694422151,
            "cv_loss": 0.04794060984,
            "test_loss": 0.03779126167
          }
        },
        "auc_interval": [
          0.2652437801,
          0.7448986758
        ],
        "sensitivity": {
          "fasting": {
            "n": 942,
            "events": 5,
            "without": 0.0336323065,
            "with_glucose": 0.03367326137
          },
          "both_labs": {
            "n": 858,
            "events": 4,
            "without": 0.03054708384,
            "with_glucose": 0.03058310194
          },
          "all_features": {
            "n": 850,
            "events": 4,
            "without": 0.03075853784,
            "with_glucose": 0.0307954161
          },
          "day330": {
            "n": 1252,
            "events": 7,
            "without": 0.03532839085,
            "with_glucose": 0.03535319508
          },
          "complete365": {
            "n": 899,
            "events": 5,
            "without": 0.03477081697,
            "with_glucose": 0.03484543045
          }
        },
        "tertiles": [
          {
            "n": 418,
            "events": 4,
            "predicted": 0.002527445972,
            "observed": 0.00956937799
          },
          {
            "n": 418,
            "events": 1,
            "predicted": 0.004703085813,
            "observed": 0.002392344498
          },
          {
            "n": 418,
            "events": 3,
            "predicted": 0.01600693177,
            "observed": 0.007177033493
          }
        ],
        "auc_minus_one": [
          0.4446227929373997,
          0.5776198119697317
        ],
        "p05_p95": [
          0.0018691381574894317,
          0.02396406941231062
        ]
      }
    }
  }
};
