%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%              LABORATORY #2 
%%%              VIDEO PROCESSING 2025-2026
%%%              VIDEO SEGMENTATION - BACKGROUND SUBTRACTION 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear all
close all
clc

addpath data


%--------------------------------------------------------------------------
%% Use this set of code lines for the thirh task in BS
% Loading input data

% Extracting frames (a set of them or, all of them). 10 frames in the example
%---------------------------------------------------------------------------

% Obtaining the background image or the template
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MISSING CODE HERE
image_template = imread('imagen0000.png');
% Fixing a threshold
th = 7;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Showing the image template
figure(1)
imshow(uint8(image_template))

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Video Segmentation
for i = 1:10
    
  % Loading image
  input_image=imread(sprintf('imagen00%02d.png',i)); %%for images

  %Extracting foreground
  [foreground,cc(i),cr(i),radius,flag]=extract_object(input_image,image_template,th);
  if flag==0
    continue
  end

  %Observing results
  figure(2)
  clf
  imshow(input_image)
  hold on
  for c = -0.97*radius: radius/20 : 0.97*radius
      r = sqrt(radius^2-c^2);
      plot(cc(i)+c,cr(i)+r,'g.')
      plot(cc(i)+c,cr(i)-r,'g.')
  end 
  hold off

  disp('Observing detection. Press any key');  
  pause;
   
   
end

% Recovering the full trajectory
cr=size(input_image,1)-cr;
figure(100)
plot(cc(2:end),cr(2:end),'--rs','LineWidth',2,'MarkerEdgeColor','k','MarkerFaceColor','k','MarkerSize',10)
axis([0 size(input_image,2) 0 size(input_image,1)])
