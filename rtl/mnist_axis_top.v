`timescale 1ns/1ps
// One packet: 196 full 32-bit beats = 784 INT8 pixels (little-endian lanes).
// One result packet: one full 32-bit beat, prediction 0..9 or FFFFFFFF on bad framing.
module mnist_axis_top (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME aclk, ASSOCIATED_BUSIF S_AXIS:M_AXIS, ASSOCIATED_RESET aresetn" *)
    input wire aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST", X_INTERFACE_PARAMETER = "XIL_INTERFACENAME aresetn, POLARITY ACTIVE_LOW" *)
    input wire aresetn,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TDATA" *)
    input wire [31:0] s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TKEEP" *)
    input wire [3:0] s_axis_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TLAST" *)
    input wire s_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TVALID" *)
    input wire s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 S_AXIS TREADY" *)
    output wire s_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TDATA" *)
    output wire [31:0] m_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TKEEP" *)
    output wire [3:0] m_axis_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TLAST" *)
    output wire m_axis_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TVALID" *)
    output wire m_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 M_AXIS TREADY" *)
    input wire m_axis_tready
);
    localparam RX=0, UNPACK=1, START=2, WAIT_DONE=3, TX=4, DRAIN=5;
    reg [2:0] state;
    reg [9:0] pixel_addr;
    reg [31:0] word_buf, result_word;
    reg [1:0] lane;
    wire core_busy, core_done;
    wire [3:0] core_result;
    wire pixel_we = (state==UNPACK);
    wire core_start = (state==START);
    assign s_axis_tready = aresetn && (state==RX || state==DRAIN);
    assign m_axis_tvalid = aresetn && state==TX;
    assign m_axis_tdata = result_word;
    assign m_axis_tkeep = 4'hF;
    assign m_axis_tlast = m_axis_tvalid;
    mnist_core core(.clk(aclk),.rst_n(aresetn),.pixel_we(pixel_we),
        .pixel_addr(pixel_addr),.pixel_data(word_buf[7:0]),.start(core_start),
        .busy(core_busy),.done(core_done),.result(core_result));
    always @(posedge aclk) begin
        if (!aresetn) begin
            state<=RX; pixel_addr<=0; word_buf<=0; lane<=0; result_word<=0;
        end else begin
            case (state)
            RX: if (s_axis_tvalid && s_axis_tready) begin
                // Reject partial beats or TLAST at the wrong address; drain until TLAST.
                if (s_axis_tkeep!=4'hF || s_axis_tlast!=(pixel_addr==780)) begin
                    result_word<=32'hFFFFFFFF;
                    if (s_axis_tlast) state<=TX;
                    else state<=DRAIN;
                end else begin
                    word_buf<=s_axis_tdata; lane<=0; state<=UNPACK;
                end
            end
            UNPACK: begin
                // One RAM write per cycle. TREADY is low during unpacking.
                word_buf<=word_buf>>8;
                if (pixel_addr==783) begin
                    state<=START;
                end else begin
                    pixel_addr<=pixel_addr+1'b1;
                    if (lane==3) state<=RX;
                    else lane<=lane+1'b1;
                end
            end
            START: state<=WAIT_DONE;
            WAIT_DONE: if (core_done && !core_busy) begin
                result_word<={28'b0,core_result}; state<=TX;
            end
            TX: if (m_axis_tvalid && m_axis_tready) begin
                pixel_addr<=0; state<=RX;
            end
            DRAIN: if (s_axis_tvalid && s_axis_tready && s_axis_tlast) state<=TX;
            default: begin state<=RX; pixel_addr<=0; end
            endcase
        end
    end
endmodule
