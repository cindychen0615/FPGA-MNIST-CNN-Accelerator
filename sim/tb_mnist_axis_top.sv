`timescale 1ns/1ps
module tb_mnist_axis_top;
    reg aclk=0, aresetn=0;
    reg [31:0] s_axis_tdata=0;
    reg [3:0] s_axis_tkeep=4'hF;
    reg s_axis_tlast=0, s_axis_tvalid=0;
    wire s_axis_tready;
    wire [31:0] m_axis_tdata;
    wire [3:0] m_axis_tkeep;
    wire m_axis_tlast,m_axis_tvalid;
    reg m_axis_tready=0;
    reg [7:0] sample [0:783];
    reg [7:0] expected [0:0];
    integer i;
    mnist_axis_top dut(.*);
    always #5 aclk=~aclk;
    task send_beat(input [31:0] d, input last);
        begin
            @(negedge aclk); s_axis_tdata=d; s_axis_tlast=last; s_axis_tvalid=1;
            @(posedge aclk);
            while (!s_axis_tready) @(posedge aclk);
            @(negedge aclk); s_axis_tvalid=0; s_axis_tlast=0;
        end
    endtask
    task send_image;
        begin
            for(i=0;i<784;i=i+4)
                send_beat({sample[i+3],sample[i+2],sample[i+1],sample[i]}, i==780);
        end
    endtask
    task receive_result(input [31:0] want);
        integer j;
        begin
            wait(m_axis_tvalid===1'b1);
            // Stall receiver to test stable valid/data/last/keep under backpressure.
            for(j=0;j<8;j=j+1) begin
                @(negedge aclk);
                if(m_axis_tvalid!==1'b1 || m_axis_tlast!==1'b1 || m_axis_tkeep!==4'hF || m_axis_tdata!==want)
                    $fatal(1,"FAIL: expected %h, got %h",want,m_axis_tdata);
            end
            m_axis_tready=1;
            @(posedge aclk); @(negedge aclk); m_axis_tready=0;
            if(m_axis_tvalid!==1'b0) $fatal(1,"duplicate response");
            $display("PASS: result=%h expected=%h",want,want);
        end
    endtask
    initial begin
        $readmemh("sample_image.mem",sample);
        $readmemh("sample_expected.mem",expected);
        repeat(5) @(negedge aclk); aresetn=1;
        send_image(); receive_result({24'b0,expected[0]});
        send_beat(32'h0,1'b1); receive_result(32'hFFFFFFFF);
        send_image(); receive_result({24'b0,expected[0]});
        $display("ALL AXIS TESTS PASSED"); $finish;
    end
    initial begin #30000000; $fatal(1,"watchdog timeout"); end
endmodule
