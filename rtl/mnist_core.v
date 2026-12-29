`timescale 1ns/1ps
`include "mnist_params.vh"
module mnist_core (
    input wire clk, input wire rst_n,
    input wire pixel_we, input wire [9:0] pixel_addr,
    input wire [7:0] pixel_data, input wire start,
    output reg busy, output reg done, output reg [3:0] result
);
    localparam IDLE=0, C_INIT=1, C_READ=2, C_MAC=3, C_POST=4,
               F_INIT=5, F_READ=6, F_MAC=7, F_SCORE=8;
    reg [3:0] state;

    reg signed [7:0] image [0:783];
    reg signed [7:0] pool1 [0:1567];
    reg signed [7:0] pool2 [0:783];
    reg signed [7:0] w1 [0:71];
    reg signed [7:0] w2 [0:1151];
    reg signed [7:0] wf [0:7839];
    reg signed [31:0] b1 [0:7];
    reg signed [31:0] b2 [0:15];
    reg signed [31:0] bf [0:9];
    initial begin
        $readmemh("conv1_weight.mem",w1);
        $readmemh("conv2_weight.mem",w2);
        $readmemh("fc_weight.mem",wf);
        $readmemh("conv1_bias.mem",b1);
        $readmemh("conv2_bias.mem",b2);
        $readmemh("fc_bias.mem",bf);
    end

    reg layer; // 0: conv1; 1: conv2
    reg [3:0] oc, px, py;
    reg [1:0] subpixel, kx;
    reg [2:0] ic;
    reg signed [7:0] d0,d1,d2,k0,k1,k2, pool_max;
    reg signed [31:0] a0,a1,a2,conv_bias;
    wire signed [15:0] p0=d0*k0, p1=d1*k1, p2=d2*k2;
    wire signed [31:0] total=a0+a1+a2+conv_bias;
    reg [9:0] fi;
    reg [3:0] cls, best_cls;
    reg signed [7:0] fd,fw;
    wire signed [15:0] fp=fd*fw;
    reg signed [31:0] fa,best_score;

    function signed [7:0] quant_relu;
        input signed [31:0] value;
        input integer shift;
        reg signed [63:0] v;
        begin
            v=value;
            if (v<=0) quant_relu=0;
            else begin
                if (shift>0) v=(v+(64'sd1 << (shift-1))) >>> shift;
                else if (shift<0) v=v <<< (-shift);
                if (v>127) quant_relu=127;
                else quant_relu=v[7:0];
            end
        end
    endfunction
    wire signed [7:0] activation = layer ? quant_relu(total,`MNIST_C2_SHIFT) : quant_relu(total,`MNIST_C1_SHIFT);
    wire signed [7:0] max_next = (activation>pool_max) ? activation : pool_max;

    // Each convolution output uses three row MACs in parallel.
    // Read one element from each kernel row; out-of-image addresses give zero.
    function signed [7:0] read_pixel;
        input integer row;
        integer x,y;
        begin
            x=2*$signed({28'b0,px})+$signed({31'b0,subpixel[0]})+$signed({30'b0,kx})-1;
            y=2*$signed({28'b0,py})+$signed({31'b0,subpixel[1]})+row-1;
            if (!layer) begin
                if (x<0 || x>=28 || y<0 || y>=28) read_pixel=0;
                else read_pixel=image[y*28+x];
            end else begin
                if (x<0 || x>=14 || y<0 || y>=14) read_pixel=0;
                else read_pixel=pool1[$signed({29'b0,ic})*196+y*14+x];
            end
        end
    endfunction
    function signed [7:0] read_weight;
        input integer row;
        begin
            if (!layer) read_weight=w1[$signed({28'b0,oc})*9+row*3+$signed({30'b0,kx})];
            else read_weight=w2[($signed({28'b0,oc})*8+$signed({29'b0,ic}))*9+row*3+$signed({30'b0,kx})];
        end
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            state<=IDLE;
            busy<=0; done<=0; result<=0;
            layer<=0; oc<=0; px<=0; py<=0; subpixel<=0; kx<=0; ic<=0;
            pool_max<=0; a0<=0; a1<=0; a2<=0; conv_bias<=0;
            d0<=0; d1<=0; d2<=0; k0<=0; k1<=0; k2<=0;
            fi<=0; cls<=0; best_cls<=0; best_score<=0; fd<=0; fw<=0; fa<=0;
        end else begin
            if (!busy && pixel_we && pixel_addr<784)
                image[pixel_addr]<=pixel_data;
            case (state)
            IDLE: if (start) begin
                busy<=1; done<=0; layer<=0; oc<=0; px<=0; py<=0;
                subpixel<=0; pool_max<=0; state<=C_INIT;
            end
            C_INIT: begin
                a0<=0; a1<=0; a2<=0; kx<=0; ic<=0;
                conv_bias<=layer ? b2[oc] : b1[oc];
                state<=C_READ;
            end
            C_READ: begin
                d0<=read_pixel(0); d1<=read_pixel(1); d2<=read_pixel(2);
                k0<=read_weight(0); k1<=read_weight(1); k2<=read_weight(2);
                state<=C_MAC;
            end
            C_MAC: begin
                a0<=a0+{{16{p0[15]}},p0};
                a1<=a1+{{16{p1[15]}},p1};
                a2<=a2+{{16{p2[15]}},p2};
                if (kx==2) begin
                    kx<=0;
                    if (!layer || ic==7) state<=C_POST;
                    else begin ic<=ic+1'b1; state<=C_READ; end
                end else begin kx<=kx+1'b1; state<=C_READ; end
            end
            C_POST: begin
                // Generate the four pixels of one 2x2 pool window consecutively.
                if (subpixel!=3) begin
                    pool_max<=max_next; subpixel<=subpixel+1'b1; state<=C_INIT;
                end else begin
                    if (!layer) pool1[oc*196+py*14+px]<=max_next;
                    else pool2[oc*49+py*7+px]<=max_next;
                    subpixel<=0; pool_max<=0; state<=C_INIT;
                    if ((!layer && px==13) || (layer && px==6)) begin
                        px<=0;
                        if ((!layer && py==13) || (layer && py==6)) begin
                            py<=0;
                            if ((!layer && oc==7) || (layer && oc==15)) begin
                                oc<=0;
                                if (!layer) layer<=1;
                                else begin cls<=0; state<=F_INIT; end
                            end else oc<=oc+1'b1;
                        end else py<=py+1'b1;
                    end else px<=px+1'b1;
                end
            end
            F_INIT: begin fi<=0; fa<=bf[cls]; state<=F_READ; end
            F_READ: begin fd<=pool2[fi]; fw<=wf[cls*784+fi]; state<=F_MAC; end
            F_MAC: begin
                fa<=fa+{{16{fp[15]}},fp};
                if (fi==783) state<=F_SCORE;
                else begin fi<=fi+1'b1; state<=F_READ; end
            end
            F_SCORE: begin
                if (cls==0 || fa>best_score) begin best_score<=fa; best_cls<=cls; end
                if (cls==9) begin
                    result<=(fa>best_score) ? cls : best_cls;
                    done<=1; busy<=0; state<=IDLE;
                end else begin cls<=cls+1'b1; state<=F_INIT; end
            end
            default: begin state<=IDLE; busy<=0; done<=0; end
            endcase
        end
    end
endmodule
