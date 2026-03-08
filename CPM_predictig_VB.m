% Connectome-based Predictive Modeling (CPM)
% Predicts VB using leave-one-subject-out (LOSO) cross-validation
% and permutation testing.
%
% Adapted from:
% Shen et al. (2017). https://doi.org/10.1038/nprot.2016.178


clear;
clc;


FC_file = '/path/to/FC.mat'; 
behav_file = '/path/to/VB.mat';
covar_file = '/path/to/Covar.mat';


load(FC_file, 'restFC');
load(behav_file, 'VB');
load(covar_file, 'STAI_Y2', 'gender', 'age')


all_mats = restFC; 
all_behav = VB;
all_covar = [STAI_Y2, gender, age];

thresh = 0.01;

no_sub = size(all_mats,3); 
no_node = size(all_mats,1); 

behav_pred_pos = zeros(no_sub,1);
behav_pred_neg = zeros(no_sub,1);
behav_pred_both = zeros(no_sub,1);


base_path = '/path/to/results';
pos_edge_path = sprintf('%s/Pos_edges/', base_path);
neg_edge_path = sprintf('%s/Neg_edges/', base_path);


for leftout = 1:no_sub;
    fprintf('\n Leaving out subj # %6.3f', leftout); 
    
    train_mats = all_mats;
    train_mats(:, :, leftout) = []; 
    train_vcts = reshape(train_mats, [], size(train_mats, 3)); 
    
    train_behav = all_behav;
    train_behav(leftout) = []; 
    
    train_covar = all_covar;
    train_covar(leftout, : ) = [];

    [r_mat, p_mat] = partialcorr(train_vcts', train_behav, train_covar, 'Type', 'Spearman');

    
    r_mat = reshape(r_mat, no_node, no_node);
    p_mat = reshape(p_mat, no_node, no_node);
    
    pos_mask = zeros(no_node, no_node);
    neg_mask = zeros(no_node, no_node);
    
    pos_edges = find(r_mat > 0 & p_mat < thresh);
    neg_edges = find(r_mat < 0 & p_mat < thresh);
    
    pos_mask(pos_edges) = 1; 
    neg_mask(neg_edges) = 1;
		
		

    filename_pos = sprintf('%sPos_Edges_%d.txt', pos_edge_path, leftout);
    save(filename_pos, 'pos_mask', '-ascii');

    filename_neg = sprintf('%sNeg_Edges_%d.txt', neg_edge_path, leftout);
    save(filename_neg, 'neg_mask', '-ascii');
    
    
    train_sumpos = zeros(no_sub-1,1); 
    train_sumneg = zeros(no_sub-1,1);
    
    for ss = 1:size(train_sumpos);
        train_sumpos(ss) = sum(sum(train_mats(:,:,ss).*pos_mask))/2;
        train_sumneg(ss) = sum(sum(train_mats(:,:,ss).*neg_mask))/2;
    end

    fit_pos = polyfit(train_sumpos, train_behav, 1);
    fit_neg = polyfit(train_sumneg, train_behav, 1);
    b_both = regress(train_behav, [train_sumpos, train_sumneg, ones(no_sub-1,1)]); 
    
    test_mat = all_mats(:,:,leftout);
    test_sumpos = sum(sum(test_mat.*pos_mask))/2;
    test_sumneg = sum(sum(test_mat.*neg_mask))/2;
    
    behav_pred_pos(leftout) = fit_pos(1)*test_sumpos + fit_pos(2);
    behav_pred_neg(leftout) = fit_neg(1)*test_sumneg + fit_neg(2);
    behav_pred_both(leftout) = b_both(1)*test_sumpos + b_both(2)*test_sumneg + b_both(3);

end


[R_pos, P_pos] = corr(behav_pred_pos, all_behav, 'Type', 'Spearman')
[R_neg, P_neg] = corr(behav_pred_neg, all_behav, 'Type', 'Spearman')
[R_both, P_both] = corr(behav_pred_both, all_behav, 'Type', 'Spearman')



filename_pred_pos = sprintf('%sPredicted_Pos.txt', base_path);
save(filename_pred_pos, 'behav_pred_pos', '-ascii');

filename_pred_neg = sprintf('%sPredicted_Neg.txt', base_path);
save(filename_pred_neg, 'behav_pred_neg', '-ascii');

filename_pred_both = sprintf('%sPredicted_Both.txt', base_path);
save(filename_pred_both, 'behav_pred_both', '-ascii');



no_iterations = 1000;
prediction_r = zeros(no_iterations, 3); 

prediction_r(1,1) = R_pos; 
prediction_r(1,2) = R_neg; 
prediction_r(1,3) = R_both;

behav_pred_pos_permutation = zeros(no_sub, 1);
behav_pred_neg_permutation = zeros(no_sub, 1);
behav_pred_both_permutation = zeros(no_sub, 1);


for it=2:no_iterations
    fprintf('\n Performing iterations %d out of %d', it, no_iterations);
   
    random_indices = randperm(no_sub);

    new_behav = all_behav(random_indices);
    new_covar = all_covar(random_indices, :);
    
    
    for leftout = 1:no_sub;
        fprintf('\n Number # %6.3f', leftout); 
        
        train_mats = all_mats;
        train_mats(:, :, leftout) = []; 
        train_vcts = reshape(train_mats, [], size(train_mats, 3)); 
    
        train_behav = new_behav;
        train_behav(leftout) = []; 
        
        train_covar = new_covar;
        train_covar(leftout, :) = [];

        
        [r_mat_permutation, p_mat_permutation] = partialcorr(train_vcts', train_behav, train_covar, 'Type', 'Spearman');

    
        r_mat_permutation = reshape(r_mat_permutation, no_node, no_node);
        p_mat_permutation = reshape(p_mat_permutation, no_node, no_node);

        pos_mask = zeros(no_node, no_node);
        neg_mask = zeros(no_node, no_node);
    
        pos_edges = find(r_mat_permutation > 0 & p_mat_permutation < thresh);
        neg_edges = find(r_mat_permutation < 0 & p_mat_permutation < thresh);

        pos_mask(pos_edges) = 1; 
        neg_mask(neg_edges) = 1;
        

        train_sumpos_permutation = zeros(no_sub-1,1); 
        train_sumneg_permutation = zeros(no_sub-1,1);
        

        for ss = 1:size(train_sumpos_permutation);
            train_sumpos_permutation(ss) = sum(sum(train_mats(:,:,ss).*pos_mask))/2;
            train_sumneg_permutation(ss) = sum(sum(train_mats(:,:,ss).*neg_mask))/2;
        end
    
        fit_pos = polyfit(train_sumpos_permutation, train_behav, 1);
        fit_neg = polyfit(train_sumneg_permutation, train_behav, 1);
        b_both_permutation = regress(train_behav, [train_sumpos_permutation, train_sumneg_permutation, ones(no_sub-1,1)]); 
    
        test_mat = all_mats(:,:,leftout);
        test_sumpos_permutation = sum(sum(test_mat.*pos_mask))/2;
        test_sumneg_permutation = sum(sum(test_mat.*neg_mask))/2;
    
        behav_pred_pos_permutation(leftout) = fit_pos(1)*test_sumpos_permutation + fit_pos(2);
        behav_pred_neg_permutation(leftout) = fit_neg(1)*test_sumneg_permutation + fit_neg(2);
        behav_pred_both_permutation(leftout) = b_both_permutation(1)*test_sumpos_permutation + b_both_permutation(2)*test_sumneg_permutation + b_both_permutation(3);

    end 


    [R_pos_permutation, P_pos_permutation] = corr(behav_pred_pos_permutation, new_behav, 'Type', 'Spearman');
    [R_neg_permutation, P_neg_permutation] = corr(behav_pred_neg_permutation, new_behav, 'Type', 'Spearman');
    [R_both_permutation, P_both_permutation] = corr(behav_pred_both_permutation, new_behav, 'Type', 'Spearman');
    
    
    prediction_r(it,1) = R_pos_permutation;
    prediction_r(it,2) = R_neg_permutation;
    prediction_r(it,3) = R_both_permutation;
    
end


sorted_prediction_r_pos = sort(prediction_r(:,1), 'descend');
position_pos = find(sorted_prediction_r_pos==R_pos);
pval_pos = sum(sorted_prediction_r_pos >= R_pos) / no_iterations


sorted_prediction_r_neg = sort(prediction_r(:,2), 'descend');
position_neg = find(sorted_prediction_r_neg==R_neg);
pval_neg = sum(sorted_prediction_r_neg >= R_neg) / no_iterations


sorted_prediction_r_both = sort(prediction_r(:,3), 'descend');
position_both = find(sorted_prediction_r_both==R_both);
pval_both = sum(sorted_prediction_r_both >= R_both) / no_iterations

filename_permu_test = sprintf('%sPermutation_1000.txt', base_path);
save(filename_permu_test, 'prediction_r', '-ascii');

