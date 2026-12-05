%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%              LABORATORY #2 
%%%              VIDEO PROCESSING 2025-2026
%%%              VIDEO SEGMENTATION - BACKGROUND SUBTRACTION 
%%%              Video part
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear all
close all
clc

addpath data


%--------------------------------------------------------------------------
%% Use this set of code lines for the thirh task in BS
% Loading input data
video=VideoReader('input-video.avi');
% Extracting frames (a set of them or, all of them). 10 frames in the example
numFrames = floor(video.Duration * video.FrameRate);  % total frames in the video
%---------------------------------------------------------------------------

% Obtaining the background image or the template
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MISSING CODE HERE
frame3 = read(video, 3);               % read frame 3
background = rgb2gray(frame3);         % convert to grayscale
background = double(background);       % convert to double for updating
mean_bg = mean(background(:));
alpha = 0.1;  % learning rate for adaptive update
th = 20;       % threshold for foreground detection

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Showing the image template
figure(1)
imshow(uint8(background))

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Video Segmentation
for i = 1:numFrames
    
  %Loading image
  %%input_image=imread(sprintf('imagen00%02d.png',i)); %%for images
  %%input_imagew = double(input_image);
  input_image = read(video, i);
  input_gray = double(rgb2gray(input_image));  % convert frame to double
  mean_bg = mean(background(:));
  mean_frame = mean(input_gray(:));
  frame_gray_normalized = input_gray * (mean_bg / mean_frame);
  
  %Extracting foreground
  [foreground,cc(i),cr(i),radius,flag]=extract_object(frame_gray_normalized,background,th);
  if flag==0
    continue
  end
  background = alpha*frame_gray_normalized + (1-alpha)*background; %update background
  %Observing results
  figure(2)
  clf
  imshow(uint8(input_gray))
  hold on
  for c = -0.97*radius: radius/20 : 0.97*radius
      r = sqrt(radius^2-c^2);
      plot(cc(i)+c,cr(i)+r,'g.')
      plot(cc(i)+c,cr(i)-r,'g.')
  end 
  hold off

  disp('Observing detection. Press any key');  
  pause (0.1);
   
   
end

% Recovering the full trajectory
cr_flipped=size(input_image,1)-cr;
figure(100)
plot(cc(2:end),cr_flipped(2:end),'--rs','LineWidth',2,'MarkerEdgeColor','k','MarkerFaceColor','k','MarkerSize',10)
axis([0 size(input_image,2) 0 size(input_image,1)])
