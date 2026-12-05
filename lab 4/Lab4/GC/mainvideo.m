clear; 
close all; 
clc;
addpath data

numFrames = 10;

%% ================= FIRST FRAME (USER INTERACTION) =================
input_image = imread('flamingo_00000.jpg');
figure(1); imshow(input_image);

L = superpixels(input_image,500);

disp('Select foreground...');
a = ginput(2);
f = drawrectangle(gca,'Position',[a(1,1) a(1,2) ...
    a(2,1)-a(1,1) a(2,2)-a(1,2)]);
foreground0 = createMask(f,input_image);

disp('Select background...');
a = ginput(2);
b = drawrectangle(gca,'Position',[a(1,1) a(1,2) ...
    a(2,1)-a(1,1) a(2,2)-a(1,2)]);
background0 = createMask(b,input_image);

%% ================= FRAME-BY-FRAME SEGMENTATION =================
IoU_frame = zeros(1,numFrames);
Recall_frame = zeros(1,numFrames);

for i = 0:numFrames-1
    
    img = imread(sprintf('flamingo_%05d.jpg',i));
    L = superpixels(img,500);
    
    BW = lazysnapping(img,L,foreground0,background0);
    
    GT = imread(sprintf('flamingo_%05d.png',i));
    GT = GT(:,:,1) > 0;
    
    TP = sum(BW(:) & GT(:));
    FP = sum(BW(:) & ~GT(:));
    FN = sum(~BW(:) & GT(:));
    
    denomIoU = TP + FP + FN;
    denomRec = TP + FN;
    
    if denomIoU == 0
        IoU_frame(i+1) = 0;
    else
        IoU_frame(i+1) = TP / denomIoU;
    end
    
    if denomRec == 0
        Recall_frame(i+1) = 0;
    else
        Recall_frame(i+1) = TP / denomRec;
    end
end

meanIoU_frame = mean(IoU_frame);
meanRecall_frame = mean(Recall_frame);

%% ================= TEMPORAL CONSISTENCY VERSION =================
IoU_temp = zeros(1,numFrames);
Recall_temp = zeros(1,numFrames);

% First frame (manual)
img = imread('flamingo_00000.jpg');
L = superpixels(img,500);
BW_prev = lazysnapping(img,L,foreground0,background0);

for i = 0:numFrames-1
    
    img = imread(sprintf('flamingo_%05d.jpg',i));
    L = superpixels(img,500);
    
    if i == 0
        BW = BW_prev;
    else
        % Use previous segmentation as seeds
        foreground = BW_prev;
        background = ~BW_prev;
        
        BW = lazysnapping(img,L,foreground,background);
        BW_prev = BW;
    end
    
    GT = imread(sprintf('flamingo_%05d.png',i));
    GT = GT(:,:,1) > 0;
    
    TP = sum(BW(:) & GT(:));
    FP = sum(BW(:) & ~GT(:));
    FN = sum(~BW(:) & GT(:));
    
    denomIoU = TP + FP + FN;
    denomRec = TP + FN;
    
    if denomIoU == 0
        IoU_temp(i+1) = 0;
    else
        IoU_temp(i+1) = TP / denomIoU;
    end
    
    if denomRec == 0
        Recall_temp(i+1) = 0;
    else
        Recall_temp(i+1) = TP / denomRec;
    end
end

meanIoU_temp = mean(IoU_temp);
meanRecall_temp = mean(Recall_temp);

%% ================= RESULTS =================
fprintf('\n=== FRAME-BY-FRAME ===\n');
fprintf('Mean IoU: %.4f\n', meanIoU_frame);
fprintf('Mean Recall: %.4f\n', meanRecall_frame);

fprintf('\n=== TEMPORAL CONSISTENCY ===\n');
fprintf('Mean IoU: %.4f\n', meanIoU_temp);
fprintf('Mean Recall: %.4f\n', meanRecall_temp);

%%===============Perfect initialization=======


%% ================= FRAME-BY-FRAME SEGMENTATION =================
IoU_frame = zeros(1,numFrames);
Recall_frame = zeros(1,numFrames);
% === First Frame Using GT as Initial Mask ===
img0 = imread('flamingo_00000.jpg');
GT0  = imread('flamingo_00000.png');

GT0 = GT0(:,:,1) > 0;   % ensure logical mask

figure;
imshow(labeloverlay(img0, GT0, 'Colormap', [0 1 0]));
title('Initial Ground Truth Mask');

% === First Frame Using GT as Initial Mask ===
foreground0 = GT0;  % Use ground truth as initial foreground mask
background0 = ~GT0;  % Use the inverse as background mask

for i = 0:numFrames-1
    
    img = imread(sprintf('flamingo_%05d.jpg',i));
    L = superpixels(img,500);
    
    BW = lazysnapping(img,L,foreground0,background0);
    
    GT = imread(sprintf('flamingo_%05d.png',i));
    GT = GT(:,:,1) > 0;
    
    TP = sum(BW(:) & GT(:));
    FP = sum(BW(:) & ~GT(:));
    FN = sum(~BW(:) & GT(:));
    
    denomIoU = TP + FP + FN;
    denomRec = TP + FN;
    
    if denomIoU == 0
        IoU_frame(i+1) = 0;
    else
        IoU_frame(i+1) = TP / denomIoU;
    end
    
    if denomRec == 0
        Recall_frame(i+1) = 0;
    else
        Recall_frame(i+1) = TP / denomRec;
    end
end

meanIoU_frame = mean(IoU_frame);
meanRecall_frame = mean(Recall_frame);

%% ================= TEMPORAL CONSISTENCY VERSION =================
IoU_temp = zeros(1,numFrames);
Recall_temp = zeros(1,numFrames);

% First frame (manual)
img = imread('flamingo_00000.jpg');
L = superpixels(img,500);
BW_prev = lazysnapping(img,L,foreground0,background0);

for i = 0:numFrames-1
    
    img = imread(sprintf('flamingo_%05d.jpg',i));
    L = superpixels(img,500);
    
    if i == 0
        BW = BW_prev;
    else
        % Use previous segmentation as seeds
        foreground = BW_prev;
        background = ~BW_prev;
        
        BW = lazysnapping(img,L,foreground,background);
        BW_prev = BW;
    end
    
    GT = imread(sprintf('flamingo_%05d.png',i));
    GT = GT(:,:,1) > 0;
    
    TP = sum(BW(:) & GT(:));
    FP = sum(BW(:) & ~GT(:));
    FN = sum(~BW(:) & GT(:));
    
    denomIoU = TP + FP + FN;
    denomRec = TP + FN;
    
    if denomIoU == 0
        IoU_temp(i+1) = 0;
    else
        IoU_temp(i+1) = TP / denomIoU;
    end
    
    if denomRec == 0
        Recall_temp(i+1) = 0;
    else
        Recall_temp(i+1) = TP / denomRec;
    end
end

meanIoU_temp = mean(IoU_temp);
meanRecall_temp = mean(Recall_temp);

%% ================= RESULTS =================
fprintf('\n=== FRAME-BY-FRAME ===\n');
fprintf('Mean IoU: %.4f\n', meanIoU_frame);
fprintf('Mean Recall: %.4f\n', meanRecall_frame);

fprintf('\n=== TEMPORAL CONSISTENCY ===\n');
fprintf('Mean IoU: %.4f\n', meanIoU_temp);
fprintf('Mean Recall: %.4f\n', meanRecall_temp);