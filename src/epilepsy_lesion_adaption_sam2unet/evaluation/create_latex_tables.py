"""
Author: Paul Korte
"""



from epilepsy_lesion_adaption_sam2unet.evaluation.evaluation import ComparisonVisualizer
import epilepsy_lesion_adaption_sam2unet.general.constants as c





# You can define the table structure using this simple structure:
# Category - name of the metric - representation type - name of the metric in the saved .csv file
table_structure_resection = [
            ("Voxel",   "Empty",            "percentage", "voxel_empty_percent"),
            ("Voxel",   "Micro-Precision",        "continuous", "voxel_precision_micro"),
            ("Voxel",   "Macro-Precision",        "continuous", "voxel_precision_macro_mean"),
            ("Voxel",   "Micro-FDR",        "continuous", "voxel_fdr_micro"),
            ("Voxel",   "Macro-FDR",        "continuous", "voxel_fdr_macro_mean"),
            
            ("Cluster", "Number/subject Predicted",   "continuous", "cluster_avg_per_subject_mean"),
            ("Cluster", "Number/subject Ground Truth",   "continuous", "cluster_gt_avg_per_subject_mean"),
            ("Cluster-Pinpointing", "Precision",        "continuous", "cluster_precision_pinpointed"),
            ("Cluster-Pinpointing", "Sensitivity",      "continuous", "cluster_sensitivity_pinpointed"),
            ("Cluster-Pinpointing", "F1 score",         "continuous", "cluster_f1_pinpointed"),
            
            ("Subject", "Pinpointing rate", "percentage", "subject_pinpointing_rate"),
            ("Subject", "Specificity",      "percentage", "subject_specificity"),
        ]

table_structure_paper = [
            ("Cluster", "Number/subject Ground Truth",   "continuous", "cluster_gt_avg_per_subject_mean")
        ]



# This code is of course not usable out of the box and requires adaption depending on the specific 
# paths and names used 
if __name__ == "__main__":

    paths_agg_csv = [
        "Data/evaluation/final_eval/eval_validation_set_2d_axial_final/aggregated_results_2D_axial_validation.csv",
        "Data/evaluation/final_eval/eval_validation_set_2.5d_axial_final/aggregated_results_2.5D_axial_validation.csv",
    ]
    
    model_names = [
        "SAM2-UNet_2D_axial",
        "SAM2-UNet_2.5D_axial",
    ]
    
    paths_agg_csv = [c.PROJECT_ROOT / p for p in paths_agg_csv]
    
    comp_vis = ComparisonVisualizer(table_structure=table_structure_paper,
                                    paths_agg_csv=paths_agg_csv,
                                    model_names=model_names)
    
    out_dir = c.DATA_ROOT / "evaluation/final_eval"
    
    df = comp_vis.create_comparison_table()
    comp_vis.export_to_latex(df=df, out_dir=out_dir, filename="validation_data_model_comparison_1")
    
    
    paths_agg_csv = [
        "Data/evaluation/final_eval/eval_validation_set_2.5d_axial_final/aggregated_results_2.5D_axial_validation.csv",
        "Data/evaluation/final_eval/eval_validation_set_2.5d_coronal_final/aggregated_results_2.5D_coronal_validation.csv",
        "Data/evaluation/final_eval/eval_validation_set_2.5d_sagittal_final/aggregated_results_2.5D_sagittal_validation.csv",
        "Data/evaluation/final_eval/eval_validation_set_2.5d_multiview_final/aggregated_results_2.5D_multiview_validation.csv"
    ]
    
    model_names = [
        "SAM2-UNet_2.5D_axial",
        "SAM2-UNet_2.5D_coronal",
        "SAM2-UNet_2.5D_sagittal",
        "SAM2-UNet_2.5D_multiview",
    ]
    
    paths_agg_csv = [c.PROJECT_ROOT / p for p in paths_agg_csv]
    
    comp_vis = ComparisonVisualizer(table_structure=table_structure_paper,
                                    paths_agg_csv=paths_agg_csv,
                                    model_names=model_names)
    
    out_dir = c.DATA_ROOT / "evaluation/final_eval"
    
    df = comp_vis.create_comparison_table()
    comp_vis.export_to_latex(df=df, out_dir=out_dir, filename="validation_data_model_comparison_2")




    
    paths_agg_csv = [
        "Data/evaluation/final_eval/eval_test_set_2d_axial_final/aggregated_results_2D_axial_test.csv",
        "Data/evaluation/final_eval/eval_test_set_2.5d_axial_final/aggregated_results_2.5D_axial_test.csv",
    ]
    
    model_names = [
        "SAM2-UNet_2D_axial",
        "SAM2-UNet_2.5D_axial",
    ]
    
    paths_agg_csv = [c.PROJECT_ROOT / p for p in paths_agg_csv]
    
    comp_vis = ComparisonVisualizer(table_structure=table_structure_resection,
                                    paths_agg_csv=paths_agg_csv,
                                    model_names=model_names)
    
    out_dir = c.DATA_ROOT / "evaluation/final_eval"
    
    df = comp_vis.create_comparison_table()
    comp_vis.export_to_latex(df=df, out_dir=out_dir, filename="test_data_model_comparison_1")
    
    
    paths_agg_csv = [
        "Data/evaluation/final_eval/eval_test_set_2.5d_axial_final/aggregated_results_2.5D_axial_test.csv",
        "Data/evaluation/final_eval/eval_test_set_2.5d_coronal_final/aggregated_results_2.5D_coronal_test.csv",
        "Data/evaluation/final_eval/eval_test_set_2.5d_sagittal_final/aggregated_results_2.5D_sagittal_test.csv",
        "Data/evaluation/final_eval/eval_test_set_2.5d_multiview_final/aggregated_results_2.5D_multiview_test.csv"
    ]
    
    model_names = [
        "SAM2-UNet_2.5D_axial",
        "SAM2-UNet_2.5D_coronal",
        "SAM2-UNet_2.5D_sagittal",
        "SAM2-UNet_2.5D_multiview",
    ]
    
    paths_agg_csv = [c.PROJECT_ROOT / p for p in paths_agg_csv]

    comp_vis = ComparisonVisualizer(table_structure=table_structure_resection,
                                    paths_agg_csv=paths_agg_csv,
                                    model_names=model_names)
    
    out_dir = c.DATA_ROOT / "evaluation/final_eval"
    
    df = comp_vis.create_comparison_table()
    comp_vis.export_to_latex(df=df, out_dir=out_dir, filename="test_data_model_comparison_2")

